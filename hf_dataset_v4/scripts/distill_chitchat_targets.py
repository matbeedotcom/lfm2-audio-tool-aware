"""
Stage 3.5 of the lfm2-tool-aware dataset pipeline.

Fills in chitchat (or any class with a ``<DISTILL_FROM_BASE>`` sentinel)
``target_text`` field by running the BASE LFM2-Audio model on the row's
user audio with a no-tools system prompt and capturing whatever the
base model says.

Why: hand-written chitchat targets ("doing well, thanks. how about
you?") memorize specific phrasings and don't generalize. v2 fine-tune
scored 100% on chitchat eval but produced ``"i don't have access to
phone calls from here."`` when a real user said ``"Hello."`` — the
model learned "tools-in-prompt + brevity → tool dispatch" because the
chitchat negative-class signal was too narrow.

Self-distilling targets from the base inherits the base's full
conversational distribution. The fine-tune just learns to keep that
distribution unchanged when tools appear in the system prompt — the
invariant we actually want.

Runs in the ``lfm2-tool-aware`` conda env (needs liquid-audio +
torch). Cache lives next to the output file by default.

Usage:
  python distill_chitchat_targets.py \\
      --in  train.with_audio.jsonl \\
      --out train.distilled.jsonl \\
      --base-model LiquidAI/LFM2.5-Audio-1.5B \\
      [--limit 50]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import wave
from pathlib import Path

import numpy as np
import torch

from liquid_audio import ChatState, LFM2AudioModel, LFM2AudioProcessor

logger = logging.getLogger("distill_chitchat_targets")

DISTILL_SENTINEL = "<DISTILL_FROM_BASE>"
BASE_SYSTEM_PROMPT = "Respond with interleaved text and audio."


# ── Audio loader (mirrors smoke_inference.py) ────────────────────────


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        n = wf.getnframes()
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"only int16 WAVs supported, got sampwidth={sw}")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


# ── Cleanup of base-model output ─────────────────────────────────────


_TERMINAL_TOKENS = ("<|text_end|>", "<|audio_end|>", "<|im_end|>",
                    "<|im_start|>", "<|audio_start|>")


def clean_distilled(text: str) -> str:
    """Strip terminal markers, dedupe spaces, drop a few common junk
    prefixes. Returns lowercase text ending in a sentence terminator.
    """
    if not text:
        return ""
    for marker in _TERMINAL_TOKENS:
        text = text.replace(marker, "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    # Take first paragraph only — base sometimes emits multi-turn
    # rambles for "tell me about yourself".
    text = text.split("\n\n", 1)[0].strip()
    # Lowercase + ensure trailing punctuation
    text = text.lower()
    if not text.endswith((".", "!", "?", "…")):
        text = text + "."
    return text


# ── Cache ────────────────────────────────────────────────────────────


def cache_key(query: str, voice: str) -> str:
    h = hashlib.sha256()
    h.update(query.encode("utf-8"))
    h.update(b"|")
    h.update(voice.encode("utf-8"))
    return h.hexdigest()


def load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("could not read cache %s: %s — starting fresh", path, e)
        return {}


def save_cache(path: Path, cache: dict[str, str]) -> None:
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False),
                    encoding="utf-8")


# ── Distillation ─────────────────────────────────────────────────────


class BaseModelDistiller:
    """Wraps base LFM2-Audio for chitchat target generation."""

    def __init__(
        self, model_id: str, device: str,
        *, max_new_tokens: int = 80,
        audio_temperature: float = 1.0, audio_top_k: int = 4,
    ) -> None:
        logger.info("loading base model %s on %s", model_id, device)
        self.processor = LFM2AudioProcessor.from_pretrained(
            model_id, device=device
        ).eval()
        self.model = LFM2AudioModel.from_pretrained(
            model_id, device=device, dtype=torch.bfloat16
        ).eval()
        self.max_new_tokens = max_new_tokens
        self.audio_temperature = audio_temperature
        self.audio_top_k = audio_top_k

    def distill(self, user_wav: np.ndarray, sample_rate: int) -> str:
        chat = ChatState(self.processor)
        chat.new_turn("system")
        chat.add_text(BASE_SYSTEM_PROMPT)
        chat.end_turn()

        wav = torch.from_numpy(user_wav).float()
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        chat.new_turn("user")
        chat.add_audio(wav, sample_rate)
        chat.end_turn()
        chat.new_turn("assistant")

        pieces: list[str] = []
        for token in self.model.generate_interleaved(
            **chat,
            max_new_tokens=self.max_new_tokens,
            audio_temperature=self.audio_temperature,
            audio_top_k=self.audio_top_k,
        ):
            if token.numel() == 1:
                piece = self.processor.text.decode(token)
                if piece:
                    pieces.append(piece)
        return clean_distilled("".join(pieces))


# ── Driver ────────────────────────────────────────────────────────────


def run(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in args.inp.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    logger.info("loaded %d rows from %s", len(rows), args.inp)

    cache_path = args.cache or args.out.with_suffix(args.out.suffix + ".cache.json")
    cache = load_cache(cache_path)
    logger.info("cache at %s (%d entries)", cache_path, len(cache))

    needs_distill = [
        r for r in rows if r.get("target_text") == DISTILL_SENTINEL
    ]
    logger.info("%d rows need distillation", len(needs_distill))

    if not needs_distill:
        # Pass-through.
        args.out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        logger.info("wrote %s — no rows needed distillation", args.out)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    distiller = BaseModelDistiller(
        model_id=args.base_model, device=device,
        max_new_tokens=args.max_new_tokens,
        audio_temperature=args.audio_temperature,
        audio_top_k=args.audio_top_k,
    )

    eval_root = args.in_root or args.inp.parent
    n_called = 0
    n_cached = 0
    n_skipped = 0

    try:
        for i, row in enumerate(rows):
            if row.get("target_text") != DISTILL_SENTINEL:
                continue
            if args.limit is not None and n_called >= args.limit:
                n_skipped += 1
                continue

            voice = row.get("user_audio_voice", "unknown")
            query = row["user_query"]
            key = cache_key(query, voice)

            # Sharding: if --shard N/M, this rank only generates for rows
            # whose cache_key bucket matches. Other shards handle the rest;
            # the merge step (or a final --shard 0/1 pass with the combined
            # cache) fills in the JSONL.
            if args.shard_world > 1:
                bucket = int(key[:8], 16) % args.shard_world
                if bucket != args.shard_rank:
                    continue

            if key in cache:
                row["target_text"] = cache[key]
                n_cached += 1
                continue

            wav_path = eval_root / row["user_audio_path"]
            if not wav_path.exists():
                logger.warning("missing wav %s — leaving sentinel", wav_path)
                n_skipped += 1
                continue
            user_wav, sr = load_wav(wav_path)

            distilled = distiller.distill(user_wav, sr)
            if not distilled:
                logger.warning("empty distillation for %r — leaving sentinel", query)
                n_skipped += 1
                continue

            cache[key] = distilled
            row["target_text"] = distilled
            n_called += 1
            if n_called % 25 == 0:
                save_cache(cache_path, cache)
                logger.info(
                    "progress: called=%d cached=%d skipped=%d",
                    n_called, n_cached, n_skipped,
                )

    finally:
        save_cache(cache_path, cache)

    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    args.out.write_text(payload, encoding="utf-8")
    logger.info(
        "wrote %s — total=%d distilled=%d cached=%d skipped=%d",
        args.out, len(rows), n_called, n_cached, n_skipped,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True,
                    help="input jsonl (stage 3 output with user_audio_path)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output jsonl with distilled targets filled in")
    ap.add_argument("--cache", type=Path, default=None,
                    help="cache file (default: <out>.cache.json)")
    ap.add_argument("--in-root", type=Path, default=None,
                    help="root for resolving user_audio_path "
                         "(default: <in-dir>)")
    ap.add_argument("--base-model", default="LiquidAI/LFM2.5-Audio-1.5B")
    ap.add_argument("--max-new-tokens", type=int, default=400,
                    help="cap on interleaved tokens (text + audio combined) "
                         "the base model emits per distillation. The n_text=6 "
                         "/ n_audio=12 interleaving pattern means ~50 text "
                         "tokens fit in ~200 total — go to 400+ for full "
                         "multi-sentence responses. "
                         "See memory note: short-responses-only-for-preamble.")
    ap.add_argument("--audio-temperature", type=float, default=1.0)
    ap.add_argument("--audio-top-k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None,
                    help="max base-model calls per run (for testing)")
    ap.add_argument("--shard", default="0/1",
                    help="N/M — this process handles only rows where "
                         "int(cache_key[:8], 16) %% M == N. Spawn 2+ "
                         "shards in parallel on separate GPUs via "
                         "`CUDA_VISIBLE_DEVICES=k python ... --shard k/M "
                         "--cache distill.cache.rk.json` then merge "
                         "the per-shard caches afterwards.")
    args = ap.parse_args()

    parts = args.shard.split("/")
    if len(parts) != 2:
        raise SystemExit(f"--shard must be N/M, got {args.shard!r}")
    args.shard_rank = int(parts[0])
    args.shard_world = int(parts[1])
    if not (0 <= args.shard_rank < args.shard_world):
        raise SystemExit(
            f"--shard {args.shard!r}: need 0 <= N < M"
        )

    run(args)


if __name__ == "__main__":
    main()

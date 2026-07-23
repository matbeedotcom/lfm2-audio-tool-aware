"""
Inference smoke test for the LFM2-Audio tool-awareness fine-tune.

Loads a fine-tuned model (state dict from accelerate's save_model output)
on top of the base LFM2-Audio architecture, runs N eval examples per
class through interleaved generation, and prints expected vs. observed
behaviour side-by-side.

What we look for per class:
  tool_match    actual ≈ a short acknowledgement that references the query
                topic and stops quickly (i.e. the model picked the right tool)
  tool_miss     actual ≈ a polite refusal naming what it can't do
  general       actual ≈ a short factual answer
  chitchat      actual ≈ a friendly conversational reply

By default we run *only* the fine-tune to keep it fast. Pass
`--compare-baseline` to also run the un-tuned model on the same inputs
— useful to confirm the fine-tune is what's causing any observed
behaviour change (and to watch for regressions on the negative
classes).

Usage:
  # Local fine-tuned checkpoint (overlay on base model):
  python smoke_inference.py \\
      --finetuned-dir tools/lfm2_tool_aware/runs/v1/final \\
      --eval-jsonl    tools/lfm2_tool_aware/eval_v1.with_audio.jsonl \\
      --n-per-class 3 \\
      [--compare-baseline]

  # Fine-tuned weights hosted on HuggingFace (full checkpoint):
  python smoke_inference.py \\
      --finetuned-dir matbee/lfm2.5-audio-tool-aware-v4.1 \\
      --eval-jsonl    tools/lfm2_tool_aware/eval_v1.with_audio.jsonl \\
      --n-per-class 3 \\
      [--compare-baseline]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from liquid_audio import ChatState, LFM2AudioModel, LFM2AudioProcessor

logger = logging.getLogger("smoke_inference")


# ── Audio I/O ─────────────────────────────────────────────────────────


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a mono int16 PCM WAV → float32 numpy in [-1, 1]."""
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


def save_wav_int16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


# ── Model loading ────────────────────────────────────────────────────


def load_finetuned(
    base_model_id: str, finetuned_dir, device: str
) -> tuple[LFM2AudioModel, LFM2AudioProcessor]:
    """
    Build the fine-tuned LFM2-Audio model.

    ``finetuned_dir`` may be:
      * a local directory containing ``model.safetensors`` (the
        accelerate save_model output) — overlaid on the base
        architecture loaded from ``base_model_id``; or
      * an HF repo id such as ``matbee/lfm2.5-audio-tool-aware-v4.1``
        hosting a complete fine-tuned checkpoint (config + weights),
        loaded directly.

    The base architecture is always loaded first so we have a
    processor skeleton to fall back to if a repo doesn't ship its own.
    """
    logger.info("loading processor + base model from %s", base_model_id)
    processor = LFM2AudioProcessor.from_pretrained(base_model_id, device=device).eval()
    model = LFM2AudioModel.from_pretrained(
        base_model_id, device=device, dtype=torch.bfloat16
    )

    if Path(finetuned_dir).is_dir() and (Path(finetuned_dir) / "model.safetensors").exists():
        # ── Local overlay path ──
        state_path = Path(finetuned_dir) / "model.safetensors"
        logger.info("overlaying fine-tuned weights from %s", state_path)
        state = load_file(str(state_path), device=device)
        # accelerate's save_model strips shared tensors (depth_embeddings.*.
        # to_logits.weight) — those will be re-tied when load_state_dict
        # restores the present weights. `strict=False` keeps us tolerant of
        # the missing tied keys.
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            logger.warning("unexpected keys in fine-tune state: %s", unexpected[:5])
        if missing:
            # Filter to "interesting" missing keys (i.e. not the tied
            # depth_embeddings ones we already know about).
            tied_pattern = "depth_embeddings"
            interesting = [k for k in missing if tied_pattern not in k]
            if interesting:
                logger.warning("missing weights in fine-tune state: %s", interesting[:5])
            else:
                logger.info(
                    "missing keys are all tied %s weights — expected and harmless",
                    tied_pattern,
                )
        model = model.eval()
        return model, processor

    # ── HF repo path ──
    repo_id = str(finetuned_dir)
    logger.info("loading fine-tuned checkpoint directly from HF repo %s", repo_id)
    model = LFM2AudioModel.from_pretrained(
        repo_id, device=device, dtype=torch.bfloat16
    ).eval()
    try:
        processor = LFM2AudioProcessor.from_pretrained(repo_id, device=device).eval()
        logger.info("loaded processor from fine-tune repo %s", repo_id)
    except Exception:  # noqa: BLE001
        logger.info("fine-tune repo has no processor — reusing base-model processor")
    return model, processor


def load_baseline(
    base_model_id: str, device: str
) -> tuple[LFM2AudioModel, LFM2AudioProcessor]:
    logger.info("loading baseline model + processor: %s", base_model_id)
    processor = LFM2AudioProcessor.from_pretrained(base_model_id, device=device).eval()
    model = LFM2AudioModel.from_pretrained(
        base_model_id, device=device, dtype=torch.bfloat16
    ).eval()
    return model, processor


# ── Inference ─────────────────────────────────────────────────────────


def _normalize_audio_code_token(t: torch.Tensor) -> torch.Tensor:
    """Reduce one yielded audio token to a 1-D length-8 codebook vector."""
    t = t.detach()
    if t.dim() == 1:
        tok = t
    elif t.dim() == 2 and t.shape[0] == 1:
        tok = t.squeeze(0)
    elif t.dim() == 2 and t.shape[1] == 1:
        tok = t.squeeze(1)
    else:
        raise ValueError(f"unexpected audio token shape: {tuple(t.shape)}")
    tok = tok.long()
    if tok.numel() != 8:
        raise ValueError(f"expected 8 Mimi codebooks, got numel={tok.numel()}")
    return tok


def decode_audio_tokens(
    audio_tokens: list[torch.Tensor], processor: LFM2AudioProcessor
) -> np.ndarray:
    """
    Decode a list of 8-codebook audio tokens through Mimi → float32 mono.

    The final yielded audio token is LFM2-Audio's end-of-audio marker
    (per-codebook value 2048). LFM2AudioNode drops it via one-token
    lookahead during streaming; the same logic applies here, just done
    after the fact since we've already collected everything.
    """
    if len(audio_tokens) <= 1:
        return np.zeros(0, dtype=np.float32)

    confirmed = audio_tokens[:-1]
    norms = [_normalize_audio_code_token(t) for t in confirmed]

    # Range-check on CPU before handing to Mimi — bad codes trigger
    # device-side asserts that poison the CUDA context.
    stacked = torch.stack(norms, dim=1).unsqueeze(0)  # [1, 8, T]
    cpu = stacked.detach().cpu()
    lo, hi = int(cpu.min().item()), int(cpu.max().item())
    if lo < 0 or hi >= 2048:
        raise ValueError(
            f"audio code out of Mimi range [0, 2047]: min={lo} max={hi}"
        )

    mimi = processor.mimi
    try:
        mimi_device = next(mimi.parameters()).device
        stacked = stacked.to(mimi_device)
    except StopIteration:
        pass

    with torch.no_grad():
        waveform = mimi.decode(stacked)[0]
    arr = waveform.detach().float().cpu().numpy()
    if arr.ndim == 2:
        arr = arr[0]
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def generate_one(
    model: LFM2AudioModel,
    processor: LFM2AudioProcessor,
    system_prompt: str,
    user_wav: np.ndarray,
    sample_rate: int,
    *,
    max_new_tokens: int = 120,
    audio_temperature: float = 1.0,
    audio_top_k: int = 4,
    collect_audio: bool = False,
) -> tuple[str, int, int, list[torch.Tensor]]:
    """Run one chat turn. Returns (decoded_text, n_text, n_audio, audio_tokens)."""
    chat = ChatState(processor)
    chat.new_turn("system")
    chat.add_text(system_prompt)
    chat.end_turn()

    wav = torch.from_numpy(user_wav).float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    chat.new_turn("user")
    chat.add_audio(wav, sample_rate)
    chat.end_turn()

    chat.new_turn("assistant")

    text_pieces: list[str] = []
    audio_tokens: list[torch.Tensor] = []
    n_text = 0
    n_audio = 0

    for token in model.generate_interleaved(
        **chat,
        max_new_tokens=max_new_tokens,
        audio_temperature=audio_temperature,
        audio_top_k=audio_top_k,
    ):
        if token.numel() == 1:
            piece = processor.text.decode(token)
            if piece:
                text_pieces.append(piece)
            n_text += 1
        else:
            if collect_audio:
                audio_tokens.append(token)
            n_audio += 1

    return "".join(text_pieces).strip(), n_text, n_audio, audio_tokens


# ── Driver ────────────────────────────────────────────────────────────


def sample_per_class(
    rows: list[dict], n_per_class: int, seed: int = 0
) -> list[dict]:
    """Deterministic per-class sample for reproducible smoke runs."""
    rng = np.random.default_rng(seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[r["class"]].append(r)
    picked: list[dict] = []
    for cls in sorted(by_class.keys()):
        pool = by_class[cls]
        idx = rng.choice(len(pool), size=min(n_per_class, len(pool)), replace=False)
        picked.extend(pool[int(i)] for i in idx)
    return picked


def fmt_tools(tools: list[str]) -> str:
    if not tools:
        return "(none)"
    return ", ".join(tools[:6]) + (" …" if len(tools) > 6 else "")


def run(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    picked = sample_per_class(rows, args.n_per_class, seed=args.seed)
    logger.info("picked %d eval rows across %d classes", len(picked),
                len({r['class'] for r in picked}))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ft_model, ft_processor = load_finetuned(args.base_model, args.finetuned_dir, device)

    bl_model = bl_processor = None
    if args.compare_baseline:
        bl_model, bl_processor = load_baseline(args.base_model, device)

    eval_root = args.eval_jsonl.parent

    print()
    print("=" * 80)
    print(f"INFERENCE SMOKE — {len(picked)} rows from {args.eval_jsonl.name}")
    print(f"fine-tuned: {args.finetuned_dir}")
    if args.compare_baseline:
        print(f"baseline:   {args.base_model}")
    print("=" * 80)

    for i, row in enumerate(picked, 1):
        wav_path = eval_root / row["user_audio_path"]
        if not wav_path.exists():
            logger.warning("missing wav %s — skipping", wav_path)
            continue
        user_wav, sr = load_wav(wav_path)

        # Inputs are 24 kHz mono from stage 3; the processor handles
        # resampling internally, but warn if we ever drift.
        if sr != args.sample_rate:
            logger.warning(
                "row %d sr=%d != %d — passing through, processor will resample",
                i, sr, args.sample_rate,
            )

        ft_text, ft_nt, ft_na, ft_audio_tokens = generate_one(
            ft_model, ft_processor, row["system_prompt"], user_wav, sr,
            max_new_tokens=args.max_new_tokens,
            collect_audio=args.save_audio_dir is not None,
        )

        bl_text = ""
        bl_audio_tokens: list[torch.Tensor] = []
        if bl_model is not None:
            bl_text, _, _, bl_audio_tokens = generate_one(
                bl_model, bl_processor, row["system_prompt"], user_wav, sr,
                max_new_tokens=args.max_new_tokens,
                collect_audio=args.save_audio_dir is not None,
            )

        print()
        print(f"[{i:>2}/{len(picked)}] {row['class']:<11s} scenario={row['scenario']}")
        print(f"     tools_listed: {fmt_tools(row['tools_listed'])}")
        print(f"     user_query:   {row['user_query']!r}")
        print(f"     expected:     {row['target_text']!r}")
        print(f"     finetuned:    {ft_text!r}   (text={ft_nt}, audio={ft_na})")
        if bl_text:
            print(f"     baseline:     {bl_text!r}")

        if args.save_audio_dir is not None:
            stem = f"{i:02d}_{row['class']}_{row['scenario']}"
            try:
                ft_wav = decode_audio_tokens(ft_audio_tokens, ft_processor)
                if ft_wav.size:
                    out = args.save_audio_dir / f"{stem}_finetuned.wav"
                    save_wav_int16(out, ft_wav, args.sample_rate)
                    print(f"     saved: {out}  ({ft_wav.size/args.sample_rate:.2f}s)")
            except Exception as exc:  # noqa: BLE001
                logger.warning("ft audio decode failed for row %d: %s", i, exc)
            if bl_audio_tokens:
                try:
                    bl_wav = decode_audio_tokens(bl_audio_tokens, bl_processor)
                    if bl_wav.size:
                        out = args.save_audio_dir / f"{stem}_baseline.wav"
                        save_wav_int16(out, bl_wav, args.sample_rate)
                        print(f"     saved: {out}  ({bl_wav.size/args.sample_rate:.2f}s)")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("baseline audio decode failed for row %d: %s",
                                   i, exc)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finetuned-dir", type=Path,
                    default=Path("tools/lfm2_tool_aware/runs/v1/final"))
    ap.add_argument("--eval-jsonl", type=Path,
                    default=Path("tools/lfm2_tool_aware/eval_v1.with_audio.jsonl"))
    ap.add_argument("--base-model", default="LiquidAI/LFM2.5-Audio-1.5B")
    ap.add_argument("--n-per-class", type=int, default=3,
                    help="how many examples to sample from each of 4 classes")
    ap.add_argument("--seed", type=int, default=0,
                    help="rng seed for the per-class sample (reproducible)")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--compare-baseline", action="store_true",
                    help="also generate from the un-tuned model — slower (2x)")
    ap.add_argument("--save-audio-dir", type=Path, default=None,
                    help="if set, decode Mimi codes from each generation "
                         "and save as 24 kHz mono WAV under this dir")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

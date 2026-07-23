"""
Stage 3 of the lfm2-tool-aware dataset pipeline.

Reads JSONL from stage 1 (synth_dataset.py) or stage 2
(rewrite_targets.py), TTSs every distinct `user_query` via Kokoro,
saves each as a 24 kHz mono float32 WAV, and writes an enriched JSONL
with an added `user_audio_path` field on every row.

Audio output:
    --audio-dir/
        af_heart_<sha256[:12]>.wav
        af_bella_<sha256[:12]>.wav
        ...

Voice is chosen deterministically per query (`voices[hash(query) %
len(voices)]`), so the same query renders to the same voice across
runs — keeping the audio cache stable. Rotating multiple voices is
critical: training on a single voice teaches the model that voice's
prosody as part of the tool-awareness signal.

Filesystem itself is the cache: a WAV already on disk is reused
unless `--force` is passed.

Usage:
  python tts_user_audio.py \\
      --in   sample_v0.rewritten.jsonl \\
      --out  sample_v0.with_audio.jsonl \\
      --audio-dir tools/lfm2_tool_aware/audio \\
      --voices af_heart,af_bella,af_sarah,bf_emma \\
      --limit 20      # cap TTS calls for a smoke test
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import wave
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np

from remotemedia.core.multiprocessing.data import RuntimeData
from remotemedia.nodes.tts import KokoroTTSNode

logger = logging.getLogger("tts_user_audio")

# Known-good voice IDs that appear in the existing codebase. Mostly
# American + British female; expand via --voices on the CLI when you
# want more diversity.
DEFAULT_VOICES: list[str] = [
    "af_heart",
    "af_bella",
    "af_sarah",
    "bf_emma",
]


def query_hash(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:12]


def pick_voice(query: str, voices: list[str]) -> str:
    """Deterministic voice assignment per query for stable caching."""
    digest = hashlib.sha256(query.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % len(voices)
    return voices[idx]


def lang_code_for_voice(voice: str) -> str:
    """Kokoro language code is the first character of the voice id."""
    if not voice:
        return "a"
    prefix = voice[0]
    return prefix if prefix in {"a", "b"} else "a"


def audio_path_for(query: str, voice: str, audio_dir: Path) -> Path:
    return audio_dir / f"{voice}_{query_hash(query)}.wav"


def _audio_chunk_to_numpy(chunk: Any, sample_rate: int) -> np.ndarray | None:
    """
    Extract float32 mono samples from a RuntimeData audio chunk.

    The Python-native `RuntimeData` (the dataclass in
    `remotemedia.core.multiprocessing.data`) exposes `payload` as a
    numpy array or bytes, with `metadata.sample_rate`. The PyO3
    RuntimeData (only present when running INSIDE the multiprocess
    runner) instead exposes `as_audio()`. We try the PyO3 path first
    for forward-compat and fall back to the dataclass shape.
    """
    if chunk is None:
        return None
    if not hasattr(chunk, "is_audio") or not chunk.is_audio():
        return None

    sr: int = sample_rate
    arr: np.ndarray | None = None

    if hasattr(chunk, "as_audio"):
        try:
            samples_bytes, sr, _ch, _fmt, _n = chunk.as_audio()
            arr = np.frombuffer(samples_bytes, dtype=np.float32).copy()
        except (TypeError, AttributeError):
            arr = None

    if arr is None:
        payload = getattr(chunk, "payload", None)
        meta = getattr(chunk, "metadata", None)
        if meta is not None and hasattr(meta, "sample_rate"):
            sr = int(meta.sample_rate or sample_rate)
        if isinstance(payload, np.ndarray):
            arr = payload.astype(np.float32, copy=False).reshape(-1).copy()
        elif isinstance(payload, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(bytes(payload), dtype=np.float32).copy()
        else:
            return None

    if sr != sample_rate:
        logger.warning(
            "TTS chunk sample rate %d != expected %d (continuing without resample)",
            sr, sample_rate,
        )
    return arr


async def collect_audio(
    node: KokoroTTSNode, text: str, sample_rate: int
) -> np.ndarray:
    """Drive one TTS call to completion, return concatenated float32 mono."""
    data = RuntimeData.text(text)
    result = node.process(data)

    chunks: list[np.ndarray] = []
    if isinstance(result, AsyncIterator) or hasattr(result, "__aiter__"):
        async for chunk in result:
            arr = _audio_chunk_to_numpy(chunk, sample_rate)
            if arr is not None and arr.size > 0:
                chunks.append(arr)
    else:
        # Single-shot fallback.
        single = await result if asyncio.iscoroutine(result) else result
        arr = _audio_chunk_to_numpy(single, sample_rate)
        if arr is not None and arr.size > 0:
            chunks.append(arr)

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def write_wav_int16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write a mono int16 WAV. ~50% smaller than float32 with no audible loss."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def relpath_from(target: Path, base: Path) -> str:
    """Path string relative to `base` if possible, else absolute string."""
    try:
        return str(target.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(target.resolve())


async def synth_for_voice(
    voice: str,
    queries: list[str],
    audio_dir: Path,
    sample_rate: int,
    device: str | None,
    force: bool,
    limit_remaining: list[int],
) -> dict[str, Path]:
    """
    Synthesize every query that needs `voice`. One KokoroTTSNode per
    voice — Kokoro doesn't support voice switching cheaply, and
    grouping by voice means we load each voice pack at most once.

    `limit_remaining` is a 1-element mutable counter so the caller can
    enforce a global TTS-call budget across voices.
    """
    result: dict[str, Path] = {}

    # Decide upfront which queries actually need synthesis (cache miss).
    work: list[tuple[str, Path]] = []
    for q in queries:
        path = audio_path_for(q, voice, audio_dir)
        if path.exists() and not force:
            result[q] = path
        else:
            work.append((q, path))

    if not work:
        logger.info("voice=%s: all %d queries already cached", voice, len(queries))
        return result

    # NB: KokoroTTSNode picks its device internally (CUDA if available).
    # `device` is accepted by the CLI for symmetry with the rewriter but
    # is not plumbed through here.
    del device
    node = KokoroTTSNode(
        node_id=f"tts_{voice}",
        voice=voice,
        lang_code=lang_code_for_voice(voice),
        sample_rate=sample_rate,
        stream_chunks=True,
    )
    logger.info(
        "voice=%s: loading kokoro (cache hits=%d, to synth=%d)",
        voice, len(queries) - len(work), len(work),
    )
    await node.initialize()

    try:
        for q, path in work:
            if limit_remaining[0] is not None and limit_remaining[0] <= 0:
                logger.info("voice=%s: hit --limit, stopping", voice)
                break
            audio = await collect_audio(node, q, sample_rate)
            if audio.size == 0:
                logger.warning("voice=%s query=%r produced no audio", voice, q)
                continue
            write_wav_int16(path, audio, sample_rate)
            duration = audio.size / sample_rate
            logger.info(
                "voice=%s wrote %s (%.2fs from %r)",
                voice, path.name, duration, q[:60],
            )
            result[q] = path
            if limit_remaining[0] is not None:
                limit_remaining[0] -= 1
    finally:
        await node.cleanup()

    return result


async def run(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in args.inp.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    logger.info("loaded %d rows from %s", len(rows), args.inp)

    voices = [v.strip() for v in args.voices.split(",") if v.strip()]
    if not voices:
        raise SystemExit("--voices must include at least one voice id")
    logger.info("voice pool: %s", voices)

    args.audio_dir.mkdir(parents=True, exist_ok=True)

    # Group distinct queries by their assigned voice. Distinct because
    # the same query can appear in multiple rows (different system
    # prompts) and we only want to TTS it once per voice.
    by_voice: dict[str, list[str]] = {v: [] for v in voices}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        q = row["user_query"]
        v = pick_voice(q, voices)
        if (q, v) in seen:
            continue
        seen.add((q, v))
        by_voice[v].append(q)

    total_distinct = sum(len(qs) for qs in by_voice.values())
    logger.info(
        "%d distinct (query, voice) pairs across %d rows", total_distinct, len(rows),
    )

    limit_remaining = [args.limit]  # mutable so subcalls can decrement

    # Synthesize voice by voice (sequential — Kokoro is GPU-bound and
    # loading multiple voice packs in parallel is more pain than gain).
    rendered: dict[tuple[str, str], Path] = {}
    for voice in voices:
        queries = by_voice[voice]
        if not queries:
            continue
        per_voice = await synth_for_voice(
            voice=voice,
            queries=queries,
            audio_dir=args.audio_dir,
            sample_rate=args.sample_rate,
            device=args.device,
            force=args.force,
            limit_remaining=limit_remaining,
        )
        for q, p in per_voice.items():
            rendered[(q, voice)] = p

    # Stamp every row with its audio path (or null when synth was
    # skipped due to --limit / errors).
    base = args.out.parent.resolve()
    out_rows: list[dict] = []
    stamped = 0
    missing = 0
    for row in rows:
        q = row["user_query"]
        v = pick_voice(q, voices)
        path = rendered.get((q, v))
        new_row = dict(row)
        new_row["user_audio_voice"] = v
        if path is not None:
            new_row["user_audio_path"] = relpath_from(path, base)
            stamped += 1
        else:
            new_row["user_audio_path"] = None
            missing += 1
        out_rows.append(new_row)

    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n"
    args.out.write_text(payload, encoding="utf-8")
    logger.info(
        "wrote %s — stamped=%d missing=%d total=%d",
        args.out, stamped, missing, len(out_rows),
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True,
                    help="input jsonl (from synth_dataset.py or rewrite_targets.py)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output jsonl with user_audio_path stamped on each row")
    ap.add_argument("--audio-dir", type=Path, required=True,
                    help="directory to write WAVs into (created if missing)")
    ap.add_argument("--voices", default=",".join(DEFAULT_VOICES),
                    help="comma-separated kokoro voice ids "
                         f"(default: {','.join(DEFAULT_VOICES)})")
    ap.add_argument("--sample-rate", type=int, default=24000,
                    help="output sample rate; LFM2-Audio expects 24000")
    ap.add_argument("--device", default=None,
                    help="device override (cuda | cuda:0 | cpu). Auto if unset.")
    ap.add_argument("--force", action="store_true",
                    help="re-render even when the target WAV already exists")
    ap.add_argument("--limit", type=int, default=None,
                    help="max distinct TTS calls (across all voices) for testing")
    args = ap.parse_args()

    asyncio.run(run(args))


if __name__ == "__main__":
    main()

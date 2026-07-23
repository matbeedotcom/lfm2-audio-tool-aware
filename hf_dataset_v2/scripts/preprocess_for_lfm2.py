"""
Stage 4 of the lfm2-tool-aware dataset pipeline.

Reads ``sample_v0.with_audio.jsonl`` (stage 3 output) and writes a
preprocessed dataset usable by liquid-audio's ``train.py`` — a series
of ``LFM2AudioTrainingSample`` records produced by piping
``ChatMessage`` lists through ``LFM2AudioChatMapper`` and
``preprocess_dataset``.

Each row is encoded as three turns:

    system     [ TextSegment(system_prompt) ]
    user       [ AudioSegment(user_audio_bytes) ]
    assistant  [ InterleavedSegment(target_text, assistant_audio_bytes) ]

InterleavedSegment is assistant-only; the mapper Mimi-encodes the audio
and weaves audio_out tokens with text tokens at the n_text=6/n_audio=12
cadence the model expects. The supervision mask covers the assistant
turn end-to-end (text + audio), so the LoRA learns to emit both
modalities for these short acknowledgements.

## Assistant-side audio

We render `target_text` to audio via Kokoro (same engine as the user
side). Rendered WAVs are cached on disk under ``--assistant-audio-dir``
keyed by sha256(text|voice) so reruns are free.

Important caveat: if the assistant voice overlaps with a user voice on
the same row, the LoRA conflates speaker identities. The default
assistant voice (`af_heart`) is also in the user voice pool — fine for
a v0 spot-check, but for a real training run set ``--assistant-voice``
to something disjoint from the user pool (e.g. ``am_adam``,
``bm_george``).

Usage:
  python preprocess_for_lfm2.py \\
      --in sample_v0.with_audio.jsonl \\
      --output-path data/lfm2_tool_aware/train \\
      --processor-model LiquidAI/LFM2.5-Audio-1.5B \\
      --assistant-voice af_heart \\
      --max-context-length 256 \\
      --limit 8   # cap for a smoke test
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np

logger = logging.getLogger("preprocess_for_lfm2")


# ── Kokoro renderer for the assistant side ───────────────────────────


def numpy_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode a float32 mono numpy array as int16 PCM WAV in-memory."""
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def lang_code_for_voice(voice: str) -> str:
    if not voice:
        return "a"
    prefix = voice[0]
    return prefix if prefix in {"a", "b"} else "a"


class KokoroAssistantRenderer:
    """
    Lightweight wrapper over ``kokoro.KPipeline`` that renders short
    assistant phrases (target_text) to mono 24 kHz float32 WAV bytes.

    Talks to KPipeline directly rather than going through remotemedia's
    KokoroTTSNode wrapper — this script is meant to run in a Python 3.12
    env with `liquid-audio` + `kokoro`, where pulling in the full
    remotemedia stack would only add ceremony.
    """

    def __init__(self, voice: str, sample_rate: int) -> None:
        self.voice = voice
        self.sample_rate = sample_rate
        self._pipeline = None

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        from kokoro import KPipeline  # local import; only needed when rendering

        self._pipeline = KPipeline(lang_code=lang_code_for_voice(self.voice))
        # Pre-fetch the voice pack so the first render isn't slow.
        try:
            self._pipeline.load_voice(self.voice)
        except Exception as e:  # noqa: BLE001
            logger.warning("load_voice(%s) warmup failed: %s", self.voice, e)
        logger.info("kokoro assistant renderer ready (voice=%s)", self.voice)

    def render(self, text: str) -> bytes:
        self._ensure_loaded()
        assert self._pipeline is not None
        chunks: list[np.ndarray] = []
        for _gs, _ps, audio in self._pipeline(text, voice=self.voice, speed=1.0):
            # KPipeline can yield torch tensors or numpy arrays depending on
            # version — normalise either to float32 numpy.
            if hasattr(audio, "detach"):
                arr = audio.detach().cpu().numpy()
            else:
                arr = np.asarray(audio)
            arr = arr.astype(np.float32, copy=False).reshape(-1)
            if arr.size > 0:
                chunks.append(arr)
        if not chunks:
            raise RuntimeError(f"kokoro returned empty audio for {text!r}")
        full = np.concatenate(chunks)
        return numpy_to_wav_bytes(full, self.sample_rate)

    def close(self) -> None:
        self._pipeline = None


def cache_key(text: str, voice: str) -> str:
    h = hashlib.sha256()
    h.update(text.encode("utf-8"))
    h.update(b"|")
    h.update(voice.encode("utf-8"))
    return h.hexdigest()[:16]


def get_or_render_assistant_audio(
    text: str,
    voice: str,
    cache_dir: Path,
    renderer: KokoroAssistantRenderer,
    sample_rate: int,
) -> bytes:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{voice}_{cache_key(text, voice)}.wav"
    if path.exists():
        return path.read_bytes()
    wav_bytes = renderer.render(text)
    path.write_bytes(wav_bytes)
    return wav_bytes


# ── Iterator that yields ChatMessage lists ───────────────────────────


def make_iterator(
    rows: list[dict],
    user_audio_root: Path,
    assistant_audio_dir: Path,
    assistant_voice: str,
    sample_rate: int,
    renderer: KokoroAssistantRenderer,
):
    """Build the ChatMessage iterator liquid-audio's preprocess expects."""
    # Lazy import so syntax check / --help work without liquid-audio.
    from liquid_audio.data.types import (
        AudioSegment,
        ChatMessage,
        InterleavedSegment,
        TextSegment,
    )

    class _Iter:
        def __iter__(self) -> Iterator[list]:
            n_emitted = 0
            n_skipped = 0
            for row in rows:
                user_audio_path = row.get("user_audio_path")
                if not user_audio_path:
                    n_skipped += 1
                    continue
                user_wav_path = user_audio_root / user_audio_path
                if not user_wav_path.exists():
                    logger.warning("missing user audio %s — skipping row", user_wav_path)
                    n_skipped += 1
                    continue

                user_audio_bytes = user_wav_path.read_bytes()
                target_text = row["target_text"]
                assistant_audio_bytes = get_or_render_assistant_audio(
                    text=target_text,
                    voice=assistant_voice,
                    cache_dir=assistant_audio_dir,
                    renderer=renderer,
                    sample_rate=sample_rate,
                )

                msgs = [
                    ChatMessage(
                        role="system",
                        content=[TextSegment(text=row["system_prompt"])],
                    ),
                    ChatMessage(
                        role="user",
                        content=[AudioSegment(audio=user_audio_bytes)],
                    ),
                    ChatMessage(
                        role="assistant",
                        content=[
                            InterleavedSegment(
                                text=target_text,
                                audio=assistant_audio_bytes,
                            ),
                        ],
                    ),
                ]
                n_emitted += 1
                if n_emitted % 25 == 0:
                    logger.info("yielded %d samples", n_emitted)
                yield msgs

            logger.info(
                "iterator drained — emitted=%d skipped=%d", n_emitted, n_skipped,
            )

    return _Iter()


# ── Main ──────────────────────────────────────────────────────────────


def run(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in args.inp.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        rows = rows[: args.limit]
    logger.info("loaded %d rows from %s", len(rows), args.inp)

    user_audio_root = args.user_audio_root or args.inp.parent
    assistant_audio_dir = args.assistant_audio_dir or (
        args.inp.parent / "assistant_audio"
    )

    renderer = KokoroAssistantRenderer(
        voice=args.assistant_voice, sample_rate=args.sample_rate
    )

    # Heavy liquid-audio imports stay scoped here so --help / syntax
    # checks succeed even when the package isn't installed.
    from liquid_audio import LFM2AudioProcessor
    from liquid_audio.data.mapper import LFM2AudioChatMapper
    from liquid_audio.data.preprocess import preprocess_dataset

    device = "cuda" if args.device is None else args.device
    logger.info(
        "loading processor %s on %s", args.processor_model, device,
    )
    processor = LFM2AudioProcessor.from_pretrained(
        args.processor_model, device=device
    ).eval()
    mapper = LFM2AudioChatMapper(processor)

    iterator = make_iterator(
        rows=rows,
        user_audio_root=user_audio_root,
        assistant_audio_dir=assistant_audio_dir,
        assistant_voice=args.assistant_voice,
        sample_rate=args.sample_rate,
        renderer=renderer,
    )

    # liquid-audio's preprocess_dataset mkdir's the leaf dir itself with
    # exist_ok=False — refuse to clobber existing output, but make sure
    # its parent exists so the mkdir succeeds on a fresh run.
    if args.output_path.exists():
        raise SystemExit(
            f"output path {args.output_path} already exists — "
            "delete it or choose a different --output-path"
        )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        preprocess_dataset(
            data=iterator,
            output_path=str(args.output_path),
            mapper=mapper,
            max_context_length=args.max_context_length,
        )
    finally:
        renderer.close()

    logger.info("preprocessed dataset written to %s", args.output_path)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True,
                    help="input jsonl (stage 3 output)")
    ap.add_argument("--output-path", type=Path, required=True,
                    help="output directory for the preprocessed dataset")
    ap.add_argument("--processor-model", default="LiquidAI/LFM2.5-Audio-1.5B",
                    help="HF repo for the LFM2-Audio processor")
    ap.add_argument("--assistant-voice", default="am_adam",
                    help="Kokoro voice for assistant audio rendering. The "
                         "default is a male voice disjoint from the user "
                         "voice pool (af_heart/af_bella/af_sarah/bf_emma); "
                         "keeping it disjoint prevents the LoRA from "
                         "conflating user and assistant speaker identities.")
    ap.add_argument("--assistant-audio-dir", type=Path, default=None,
                    help="cache dir for rendered assistant WAVs "
                         "(default: <in-dir>/assistant_audio)")
    ap.add_argument("--user-audio-root", type=Path, default=None,
                    help="root for resolving user_audio_path "
                         "(default: <in-dir>)")
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--max-context-length", type=int, default=256,
                    help="passes through to liquid-audio's preprocess_dataset")
    ap.add_argument("--device", default=None,
                    help="device for the LFM2-Audio processor (cuda | cpu)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap rows for smoke testing")
    args = ap.parse_args()

    run(args)


if __name__ == "__main__":
    main()

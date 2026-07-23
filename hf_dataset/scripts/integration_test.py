"""
Integration test — drive the fine-tuned LFM2-Audio model through the
SDK's ``LFM2AudioNode`` wrapper rather than direct ``liquid_audio``.

This validates that the fine-tune behaves the same when going through:
  - the multi-process-capable async generator API,
  - RuntimeData.audio / .text in & out,
  - the same lifecycle the s2s pipelines use (`initialize()` → many
    `process(data)` turns → `cleanup()`).

It's the smoke-inference equivalent at the SDK layer. The behavior
check is the same as ``smoke_inference.py`` — pull a few eval rows,
feed audio + system prompt, capture the text stream, optionally save
the assistant audio.

Why this isn't the *full* s2s-tool-orchestrator integration:
the orchestrator manifest uses the **lfm25-audio-onnx** plugin, which
embeds a baked ONNX graph. Swapping in the fine-tuned weights there
requires an ONNX export of our new model — a separate workstream.
This driver validates the fine-tune in the Python LFM2-Audio path
(used by ``examples/lfm2_audio_typed_rpc_chat.py`` and the
instruct-then-audio chain in [[s2s_instruct_then_audio]]).

Usage:
  # Local fine-tuned checkpoint:
  python tools/lfm2_tool_aware/integration_test.py \\
      --hf-repo tools/lfm2_tool_aware/runs/v1/final \\
      --eval-jsonl tools/lfm2_tool_aware/eval_v1.with_audio.jsonl \\
      --n-per-class 2

  # Fine-tuned weights hosted on HuggingFace:
  python tools/lfm2_tool_aware/integration_test.py \\
      --hf-repo matbee/lfm2.5-audio-tool-aware-v4.1 \\
      --eval-jsonl tools/lfm2_tool_aware/eval_v1.with_audio.jsonl \\
      --n-per-class 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

logger = logging.getLogger("integration_test")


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


def save_wav_int16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def sample_per_class(rows: list[dict], n_per_class: int, seed: int = 0) -> list[dict]:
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


async def drive_one_turn(node, system_prompt: str, user_wav: np.ndarray, sr: int):
    """
    Run one user turn through LFM2AudioNode.

    The SDK pattern: set the system prompt via the (in-process) setter,
    then feed RuntimeData.audio into process() and drain the async
    generator. We collect emitted text + raw audio numpy chunks.
    """
    from remotemedia.core.multiprocessing.data import RuntimeData

    node.set_system_prompt(system_prompt)
    node.reset_history()

    audio_in = RuntimeData.audio(user_wav.astype(np.float32), sr, channels=1)

    text_pieces: list[str] = []
    audio_chunks: list[np.ndarray] = []

    async for chunk in node.process(audio_in):
        if chunk is None:
            continue
        if hasattr(chunk, "is_text") and chunk.is_text():
            text_pieces.append(chunk.as_text())
        elif hasattr(chunk, "is_audio") and chunk.is_audio():
            payload = getattr(chunk, "payload", None)
            if isinstance(payload, np.ndarray):
                audio_chunks.append(
                    payload.astype(np.float32, copy=False).reshape(-1)
                )

    text = "".join(text_pieces).strip()
    audio = (
        np.concatenate(audio_chunks).astype(np.float32, copy=False)
        if audio_chunks
        else np.zeros(0, dtype=np.float32)
    )
    return text, audio


def fmt_tools(tools: list[str]) -> str:
    if not tools:
        return "(none)"
    return ", ".join(tools[:6]) + (" …" if len(tools) > 6 else "")


async def run(args: argparse.Namespace) -> None:
    # Defer heavy imports so --help is fast.
    from remotemedia.nodes.ml.lfm2_audio import LFM2AudioNode

    rows = [
        json.loads(line)
        for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    picked = sample_per_class(rows, args.n_per_class, seed=args.seed)
    logger.info(
        "picked %d eval rows across %d classes",
        len(picked), len({r["class"] for r in picked}),
    )

    # Resolve hf_repo. If it points to an existing directory, the
    # patched LFM2AudioNode.initialize() will route it through
    # liquid_audio's local-Path branch.
    hf_repo = args.hf_repo
    if Path(hf_repo).is_dir():
        hf_repo = str(Path(hf_repo).resolve())
        logger.info("using local fine-tuned checkpoint: %s", hf_repo)
    else:
        logger.info("using HF repo id: %s", hf_repo)

    node = LFM2AudioNode(
        node_id="lfm2_integration_test",
        hf_repo=hf_repo,
        device=args.device,
        audio_temperature=args.audio_temperature,
        audio_top_k=args.audio_top_k,
        max_new_tokens=args.max_new_tokens,
        sample_rate=args.sample_rate,
    )
    await node.initialize()

    eval_root = args.eval_jsonl.parent

    print()
    print("=" * 80)
    print(f"SDK INTEGRATION TEST — {len(picked)} rows via LFM2AudioNode")
    print(f"hf_repo: {hf_repo}")
    print("=" * 80)

    try:
        for i, row in enumerate(picked, 1):
            wav_path = eval_root / row["user_audio_path"]
            if not wav_path.exists():
                logger.warning("missing wav %s — skipping", wav_path)
                continue
            user_wav, sr = load_wav(wav_path)

            text, audio = await drive_one_turn(
                node, row["system_prompt"], user_wav, sr,
            )

            print()
            print(f"[{i:>2}/{len(picked)}] {row['class']:<11s} scenario={row['scenario']}")
            print(f"     tools_listed: {fmt_tools(row['tools_listed'])}")
            print(f"     user_query:   {row['user_query']!r}")
            print(f"     expected:     {row['target_text']!r}")
            print(f"     sdk output:   {text!r}")
            if audio.size > 0:
                print(f"     audio:        {audio.size/args.sample_rate:.2f}s "
                      f"({audio.size} samples)")
                if args.save_audio_dir is not None:
                    stem = f"{i:02d}_{row['class']}_{row['scenario']}.wav"
                    save_wav_int16(args.save_audio_dir / stem, audio, args.sample_rate)
                    print(f"     saved:        {args.save_audio_dir / stem}")
            else:
                print("     audio:        (none)")
    finally:
        await node.cleanup()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-repo", default="matbee/lfm2.5-audio-tool-aware-v4.1",
                    help="local checkpoint dir OR HF repo id "
                         "(e.g. matbee/lfm2.5-audio-tool-aware-v4.1)")
    ap.add_argument("--eval-jsonl", type=Path,
                    default=Path("tools/lfm2_tool_aware/eval_v1.with_audio.jsonl"))
    ap.add_argument("--n-per-class", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--audio-temperature", type=float, default=1.0)
    ap.add_argument("--audio-top-k", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--save-audio-dir", type=Path, default=None,
                    help="if set, save the assistant audio per turn here")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

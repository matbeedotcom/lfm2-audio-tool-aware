"""
Validate that a v4.1+ fine-tune actually emits the tool-invocation blip's
Mimi codewords as the first audio frames of every tool_match output.

The model's success on the smoke eval is indirect evidence the blip
prefix is being learned, but the whole architectural point of the blip
is *codeword detection* by the coordinator — the audio doesn't even
have to sound right, the codes just need to match the saved
fingerprint. This script directly compares.

Usage:
    # Local fine-tuned checkpoint:
    python validate_blip_emission.py \
        --finetuned-dir tools/lfm2_tool_aware/runs/v4_1/final \
        --eval-jsonl    tools/lfm2_tool_aware/eval_v4.distilled.jsonl \
        --blip-codes    tools/lfm2_tool_aware/blips/tool_invoke.codes.npy \
        --n 20

    # Fine-tuned weights hosted on HuggingFace:
    python validate_blip_emission.py \
        --finetuned-dir matbee/lfm2.5-audio-tool-aware-v4.1 \
        --eval-jsonl    tools/lfm2_tool_aware/eval_v4.distilled.jsonl \
        --blip-codes    tools/lfm2_tool_aware/blips/tool_invoke.codes.npy \
        --n 20
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

# Reuse smoke_inference's loader + generate_one to avoid duplicating
# the ChatState + state_dict gymnastics.
sys.path.insert(0, str(Path(__file__).parent))
from smoke_inference import (  # type: ignore
    generate_one, load_finetuned, load_wav, sample_per_class,
)


def stack_first_frames(audio_tokens: list[torch.Tensor], n_frames: int) -> np.ndarray | None:
    """Stack the first `n_frames` audio tokens into shape (n_codebooks, n_frames).
    Returns None if fewer than n_frames audio tokens were produced."""
    if len(audio_tokens) < n_frames:
        return None
    frames = []
    for t in audio_tokens[:n_frames]:
        arr = t.detach().cpu().numpy().squeeze()
        if arr.ndim == 0:
            return None  # text token slipped in
        frames.append(arr.reshape(-1))
    return np.stack(frames, axis=1)  # (n_codebooks, n_frames)


def compare(generated: np.ndarray, blip: np.ndarray,
            match_codebooks: list[int] | None = None,
            match_mode: str = "all") -> dict:
    """Per-codebook + exact-frame match. blip shape: (n_codebooks, n_frames).

    ``match_codebooks`` (optional): restrict ``exact_match`` and
    ``all_first_frame`` verdicts to a subset of codebooks (the realistic
    coordinator detection path — Mimi's cb0 is the semantic codebook
    and the model reproduces it ~95% reliably even when the full
    8-codebook blip isn't bit-exact).

    ``match_mode``: how to combine multiple codebooks.
      - ``"all"`` (default): all listed codebooks must match (AND).
      - ``"any"``: any listed codebook matches → detected (OR).
        Use this to model an OR-detector that fires if cb0 hits OR
        cb3 hits — useful when the two have ~independent failure
        modes and the coordinator can afford a false-positive rate
        of 0% (the blip's specific codes are vanishingly unlikely
        to appear in normal speech by chance)."""
    assert generated.shape == blip.shape, f"{generated.shape} vs {blip.shape}"
    n_cb, n_fr = blip.shape
    pos_eq = (generated == blip)
    if match_codebooks is None:
        all_match    = bool(pos_eq.all())
        first_match  = bool(pos_eq[:, 0].all())
    else:
        per_cb_all   = [bool(pos_eq[i].all())    for i in match_codebooks]
        per_cb_first = [bool(pos_eq[i, 0])       for i in match_codebooks]
        if match_mode == "all":
            all_match   = all(per_cb_all)
            first_match = all(per_cb_first)
        elif match_mode == "any":
            all_match   = any(per_cb_all)
            first_match = any(per_cb_first)
        else:
            raise ValueError(f"unknown match_mode={match_mode!r}")
    return {
        "exact_match":      all_match,
        "all_first_frame":  first_match,
        "n_matching_pos":   int(pos_eq.sum()),
        "n_total_pos":      int(n_cb * n_fr),
        "match_pct":        float(pos_eq.sum() / (n_cb * n_fr) * 100.0),
        "per_codebook_pct": [float(pos_eq[i].mean() * 100.0) for i in range(n_cb)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finetuned-dir", type=Path, required=True)
    ap.add_argument("--eval-jsonl",    type=Path, required=True)
    ap.add_argument("--blip-codes",    type=Path, required=True)
    ap.add_argument("--n",             type=int, default=20,
                    help="number of tool_match rows to test")
    ap.add_argument("--seed",          type=int, default=42)
    ap.add_argument("--sample-rate",   type=int, default=16000)
    ap.add_argument("--max-new",       type=int, default=20,
                    help="we only need the first few audio frames")
    ap.add_argument("--base-model",    default="LiquidAI/LFM2.5-Audio-1.5B")
    ap.add_argument("--device",        default="cuda")
    ap.add_argument("--audio-top-k",   type=int, default=4,
                    help="generate_one's audio sampling top-k. "
                         "Pass 1 for greedy — needed if you want exact "
                         "codeword reproduction.")
    ap.add_argument("--audio-temperature", type=float, default=1.0,
                    help="generate_one's audio sampling temperature.")
    ap.add_argument("--match-cb0-only", action="store_true",
                    help="Restrict exact-match verdict to Mimi's cb0 "
                         "(semantic codebook). The realistic coordinator "
                         "detection path: cb0 matches the blip ~95%% "
                         "reliably per position; the full 8-codebook "
                         "blip is not bit-exact reproducible.")
    ap.add_argument("--match-codebooks", type=str, default=None,
                    help="Comma-separated codebook indices to use for "
                         "exact-match (e.g. '0,3'). Overrides "
                         "--match-cb0-only.")
    ap.add_argument("--match-mode", choices=("all", "any"), default="all",
                    help="How to combine multiple --match-codebooks. "
                         "'all' = all listed cb must match (AND). "
                         "'any' = any listed cb matches (OR) — useful "
                         "for cb0/cb3 dual-detector since their misses "
                         "are independent and blip codes are unique "
                         "enough that the OR's FPR is effectively zero.")
    args = ap.parse_args()

    if args.match_codebooks is not None:
        match_codebooks = [int(x) for x in args.match_codebooks.split(",")]
    elif args.match_cb0_only:
        match_codebooks = [0]
    else:
        match_codebooks = None

    blip = np.load(args.blip_codes).squeeze(0)  # (n_codebooks, n_frames)
    n_cb, n_fr = blip.shape
    print(f"blip: {n_cb} codebooks × {n_fr} frames at 12.5 Hz "
          f"({n_fr * 80} ms)")
    if match_codebooks is not None:
        print(f"matcher: exact-match restricted to codebooks {match_codebooks} "
              f"(mode={args.match_mode!r}, blip codes: {blip[match_codebooks].tolist()})")

    print(f"loading model from {args.finetuned_dir} (base {args.base_model}) …")
    model, processor = load_finetuned(args.base_model, args.finetuned_dir, args.device)

    rows = [json.loads(l) for l in args.eval_jsonl.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("class") == "tool_match"]
    picked = sample_per_class(rows, n_per_class=args.n, seed=args.seed)
    print(f"sampled {len(picked)} tool_match rows")

    user_audio_root = args.eval_jsonl.parent

    results = []
    for i, row in enumerate(picked, 1):
        wav_path = user_audio_root / row["user_audio_path"]
        if not wav_path.exists():
            print(f"  [{i}/{len(picked)}] missing user audio {wav_path} — skipping")
            continue
        user_wav, sr = load_wav(wav_path)
        _text, _nt, _na, audio_tokens = generate_one(
            model, processor,
            system_prompt=row["system_prompt"],
            user_wav=user_wav,
            sample_rate=sr,
            max_new_tokens=args.max_new,
            audio_temperature=args.audio_temperature,
            audio_top_k=args.audio_top_k,
            collect_audio=True,
        )
        generated = stack_first_frames(audio_tokens, n_fr)
        if generated is None:
            results.append({"i": i, "outcome": "no_audio_frames"})
            print(f"  [{i:>2}/{len(picked)}] no audio frames (only text) — likely refusal")
            continue
        cmp = compare(generated, blip,
                      match_codebooks=match_codebooks,
                      match_mode=args.match_mode)
        results.append({"i": i, "outcome": "checked", **cmp})
        tag = "EXACT" if cmp["exact_match"] else ("first" if cmp["all_first_frame"] else "no")
        print(f"  [{i:>2}/{len(picked)}] match={cmp['match_pct']:>5.1f}% "
              f"({cmp['n_matching_pos']:>2}/{cmp['n_total_pos']}) frame0={cmp['all_first_frame']} [{tag}]")

    print()
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    checked = [r for r in results if r["outcome"] == "checked"]
    no_audio = sum(1 for r in results if r["outcome"] == "no_audio_frames")
    if not checked:
        print("no rows produced enough audio frames to check")
        return
    exact = sum(1 for r in checked if r["exact_match"])
    first = sum(1 for r in checked if r["all_first_frame"])
    avg_match_pct = sum(r["match_pct"] for r in checked) / len(checked)
    print(f"  rows checked       : {len(checked)} / {len(picked)} "
          f"({no_audio} produced no audio frames)")
    print(f"  exact blip match   : {exact} / {len(checked)} ({exact/len(checked)*100:.1f}%)")
    print(f"  first-frame match  : {first} / {len(checked)} ({first/len(checked)*100:.1f}%)")
    print(f"  avg codeword match : {avg_match_pct:.1f}%")
    per_cb = [
        sum(r["per_codebook_pct"][i] for r in checked) / len(checked)
        for i in range(n_cb)
    ]
    print(f"  per codebook       : " + ", ".join(f"cb{i}={p:.0f}%" for i, p in enumerate(per_cb)))
    print()
    if exact / len(checked) >= 0.5:
        print(f"  VERDICT: emission CONFIRMED — coordinator can detect blip")
    elif first / len(checked) >= 0.7:
        print(f"  VERDICT: partial — first frame matches consistently, second drifts")
    elif avg_match_pct >= 70:
        print(f"  VERDICT: codeword distribution shifted toward blip but not exact match")
    else:
        print(f"  VERDICT: blip NOT emitted — smoke score win was coincidence")


if __name__ == "__main__":
    main()

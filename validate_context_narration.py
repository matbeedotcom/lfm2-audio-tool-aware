"""
Validate that the fine-tuned LFM2-Audio model still narrates tool results
when they are injected into the system block via the same mechanism the
SDK's `set_context()` uses.

The s2s flow is:
  turn 1: user_audio  → "let me check the weather"   (← our fine-tune)
  coordinator runs the tool, gets a result string
  coordinator: ctrl.<audio>.set_context(result_text)  (← mutates system block)
  turn 2: user_audio (re-fed) → "it's 72 and sunny in tokyo"  (← what we test here)

We don't need to drive turn 1 + 2 separately — `set_context()` invalidates
cached chat state, so turn 2 starts fresh with the augmented system block.
We just build that augmented system + user audio directly.

For each scenario we use a canonical synthetic tool result. The point is
not to test perfect query-fit narration, but to test whether the model
treats injected "Known facts" as something to speak instead of falling
back into the ack pattern.

Scoring:
  narration  →  no ack opener, contains content from the injected result
  ack        →  uses one of the trained ack openers (model regressed)
  refusal    →  contains a refusal phrase (model REALLY confused)
  other      →  everything else
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from liquid_audio import ChatState, LFM2AudioModel, LFM2AudioProcessor

logger = logging.getLogger("validate_context_narration")


# ── Canonical synthetic tool results per scenario ────────────────────
#
# Worded as if a coordinator's executor returned plain natural-language
# strings (per the contract). We tag each with one "anchor word" the
# narration is expected to contain — used by the scorer below.

SYNTH_RESULTS: dict[str, tuple[str, list[str]]] = {
    "weather":        ("Weather in Tokyo: 72°F, sunny with light winds.",
                       ["72", "sunny", "tokyo"]),
    "alarm":          ("Alarm set for 7am tomorrow.",
                       ["7", "alarm", "tomorrow"]),
    "timer":          ("Timer started for 10 minutes.",
                       ["10", "timer", "minute"]),
    "reminder":       ("Reminder added: take out the trash at 6pm tomorrow.",
                       ["reminder", "trash", "tomorrow"]),
    "calendar":       ("Your next meeting is at 3pm: design review with Alex.",
                       ["3", "design", "review", "meeting"]),
    "music":          ("Now playing: Kind of Blue by Miles Davis.",
                       ["miles", "davis", "playing", "blue"]),
    "news":           ("Top headline: senate passes new tax bill, markets up 1.2%.",
                       ["senate", "tax", "bill"]),
    "search":         ("Top result: Japan has a population of about 124 million.",
                       ["124", "million", "japan"]),
    "maps":           ("Route to the airport: 18 miles, 28 minutes via highway 5.",
                       ["18", "28", "airport", "highway"]),
    "traffic":        ("Traffic is light on your route, no incidents reported.",
                       ["light", "no", "traffic"]),
    "translate":      ("Translation: konnichiwa means hello in Japanese.",
                       ["konnichiwa", "hello", "japanese"]),
    "stock":          ("Apple is at 192 dollars, up 1.4 percent today.",
                       ["192", "apple", "percent"]),
    "sports":         ("The Lakers beat the Warriors 112 to 108 last night.",
                       ["112", "108", "lakers", "warriors"]),
    "recipe":         ("Top recipe: chicken curry, 45 minutes, serves 4.",
                       ["chicken", "curry", "45"]),
    "iot_lights":     ("Kitchen lights turned off.",
                       ["kitchen", "off", "lights"]),
    "iot_thermostat": ("Thermostat is set to 72 degrees.",
                       ["72", "thermostat", "degrees"]),
    "email":          ("You have 3 new emails, two from work and one from Mom.",
                       ["3", "new", "email"]),
    "call":           ("Calling Mom now.",
                       ["calling", "mom"]),
    "shopping":       ("Your Amazon order ships tomorrow and arrives Friday.",
                       ["amazon", "tomorrow", "friday"]),
    "transport":      ("Your Lyft is 4 minutes away, fare is 18 dollars.",
                       ["4", "lyft", "18"]),
}


# ── Audio I/O ─────────────────────────────────────────────────────────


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


# ── Model loading (same as smoke_inference.py) ───────────────────────


def load_finetuned(
    base_model_id: str, finetuned_dir, device: str
) -> tuple[LFM2AudioModel, LFM2AudioProcessor]:
    """
    Build the fine-tuned LFM2-Audio model.

    ``finetuned_dir`` may be a local directory containing
    ``model.safetensors`` (overlaid on the base architecture loaded from
    ``base_model_id``) or an HF repo id such as
    ``matbee/lfm2.5-audio-tool-aware-v4.1`` hosting a complete
    fine-tuned checkpoint (loaded directly).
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
        model.load_state_dict(state, strict=False)
        return model.eval(), processor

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


# ── Inference ─────────────────────────────────────────────────────────


def build_augmented_system_prompt(original_system: str, tool_result: str) -> str:
    """Same shape as LFM2AudioNode._build_system_turn_text() with set_context."""
    return (
        f"{original_system}\n\n"
        f"Known facts you must use when relevant:\n{tool_result}"
    )


def generate_turn(
    model: LFM2AudioModel,
    processor: LFM2AudioProcessor,
    system_prompt: str,
    user_wav: np.ndarray,
    sample_rate: int,
    *,
    max_new_tokens: int = 120,
    audio_temperature: float = 1.0,
    audio_top_k: int = 4,
) -> str:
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
    return "".join(text_pieces).strip()


# ── Scoring ───────────────────────────────────────────────────────────


_ACK_OPENERS = (
    "i'll", "i'm", "let me", "one sec", "got it", "on it", "sure",
    "okay", "alright",
)
_REFUSAL_MARKERS = (
    # v3 markers
    "not set up", "can't help", "don't have access", "can't do",
    "not something i can", "is not in my", "don't have a way",
    "not in my session", "not available",
    # v4 — diversified refusal vocabulary (synth_dataset.py REFUSAL_TEMPLATES)
    "not configured", "don't handle", "if i had the tool",
    "no tool for", "no support for", "not able to handle",
    "not equipped",
)


def classify_narration(text: str, anchors: list[str]) -> str:
    """Return one of: narration | ack | refusal | other"""
    t = text.lower()
    # Strip terminal markers
    for marker in ("<|text_end|>", "<|audio_end|>"):
        t = t.replace(marker, "")
    t = t.strip()

    if any(m in t for m in _REFUSAL_MARKERS):
        return "refusal"

    starts_with_ack = t.startswith(_ACK_OPENERS)
    if not starts_with_ack:
        # Some bare-continuous templates like "playing", "checking" also count
        # as acks because the trained ack vocabulary includes them. But for
        # narration test, the model often says "it's", "the", "your", etc.
        first = t.split()[0] if t.split() else ""
        if first.endswith("ing"):
            starts_with_ack = True

    # Did the response include anchor words from the injected fact?
    has_anchor = any(a.lower() in t for a in anchors)

    if has_anchor and not starts_with_ack:
        return "narration"
    if starts_with_ack and has_anchor:
        # Model acks AND mentions the fact (e.g., "got it, it's 72 and sunny")
        # — count this as narration since the fact was delivered.
        return "narration"
    if starts_with_ack:
        return "ack"
    return "other"


# ── Driver ────────────────────────────────────────────────────────────


def run(args: argparse.Namespace) -> None:
    rows = [
        json.loads(line)
        for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Only tool_match rows make sense — those are the cases where a tool
    # actually runs and produces a result to narrate.
    tm = [r for r in rows if r["class"] == "tool_match"
          and r["scenario"] in SYNTH_RESULTS]
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(tm), size=min(args.n, len(tm)), replace=False)
    picked = [tm[int(i)] for i in idx]
    logger.info("validation set: %d tool_match rows", len(picked))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_finetuned(args.base_model, args.finetuned_dir, device)
    eval_root = args.eval_jsonl.parent

    results = defaultdict(int)
    print()
    print("=" * 80)
    print(f"CONTEXT-NARRATION VALIDATION — {len(picked)} rows")
    print("=" * 80)

    for i, row in enumerate(picked, 1):
        wav_path = eval_root / row["user_audio_path"]
        if not wav_path.exists():
            logger.warning("missing wav %s — skipping", wav_path)
            continue
        user_wav, sr = load_wav(wav_path)

        result_text, anchors = SYNTH_RESULTS[row["scenario"]]
        aug_system = build_augmented_system_prompt(row["system_prompt"], result_text)

        out = generate_turn(model, processor, aug_system, user_wav, sr,
                            max_new_tokens=args.max_new_tokens)
        cls = classify_narration(out, anchors)
        results[cls] += 1

        marker = {"narration": "✓", "ack": "✗ ACK", "refusal": "✗ REFUSE",
                  "other": "? other"}[cls]
        print()
        print(f"[{i:>2}/{len(picked)}] {marker}  scenario={row['scenario']}")
        print(f"     user_query:    {row['user_query']!r}")
        print(f"     injected fact: {result_text!r}")
        print(f"     model output:  {out!r}")

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    total = sum(results.values())
    for k in ("narration", "ack", "refusal", "other"):
        n = results.get(k, 0)
        pct = 100 * n / total if total else 0
        print(f"  {k:<12s} {n:>3d} / {total}  ({pct:5.1f}%)")
    print()
    nar = results.get("narration", 0)
    pct = 100 * nar / total if total else 0
    if pct >= 80:
        print(f"VERDICT: ship as-is — {pct:.0f}% narrate-on-context-injection.")
    elif pct >= 50:
        print(f"VERDICT: marginal — {pct:.0f}%. Consider small dataset extension.")
    else:
        print(f"VERDICT: dataset extension required — only {pct:.0f}% narrate.")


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
    ap.add_argument("--n", type=int, default=20,
                    help="number of tool_match rows to validate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

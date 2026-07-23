"""
Score a ``smoke_inference.py`` text-dump and report per-class accuracy
+ the failing rows.

This was an inline heredoc through v1-v3 evals; the inline version had a
bug where any output starting with an ``-ing`` word (``connecting``,
``playing``, ``calling``) was treated as an ack opener. That's right
for ``tool_match`` (the trained ack vocabulary includes bare
present-continuous like ``"checking"``) but **wrong** for
``tool_result_speak``, where ``"connecting you to mom."`` is legitimate
narration and should not be flagged as an ack regression.

Usage:
    python tools/lfm2_tool_aware/score_smoke_eval.py /tmp/v3_eval_full.txt
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

# Explicit ack tokens — the trained ack vocabulary.
ACK_OPENERS = (
    "i'll", "i'm", "let me", "one sec", "got it", "on it", "sure",
    "okay", "alright",
)
REFUSAL_MARKERS = (
    # v3 markers (kept for back-compat)
    "not set up", "can't help", "don't have access", "can't do",
    "not something i can", "is not in my", "don't have a way",
    "not in my session", "not available",
    # v4 — expanded to match the diversified REFUSAL_TEMPLATES in
    # synth_dataset.py. Each marker should be specific enough that it
    # only fires on refusal-shaped outputs, not on incidental phrasing.
    "not configured", "don't handle", "if i had the tool",
    "no tool for", "no support for", "not able to handle",
    "not equipped",
)


def is_refusal(t: str) -> bool:
    return any(m in t.lower() for m in REFUSAL_MARKERS)


def starts_with_ack(t: str, *, allow_ing: bool) -> bool:
    """
    ``allow_ing=True`` means bare ``-ing`` words count as ack openers
    (right for tool_match scoring). ``allow_ing=False`` means they don't
    (right for tool_result_speak / non_tool scoring, where narration
    legitimately starts with ``calling``, ``connecting``, ``playing``).
    """
    t = t.lower().strip()
    if t.startswith(ACK_OPENERS):
        return True
    if allow_ing:
        parts = t.split()
        if parts and parts[0].endswith("ing"):
            return True
    return False


def parse_blocks(txt: str) -> list[tuple]:
    return re.findall(
        r"\[\s*(\d+)/(\d+)\]\s+(\w+)\s+scenario=(\S+).*?\n"
        r"\s+tools_listed:\s+(.*?)\n"
        r"\s+user_query:\s+(.*?)\n"
        r"\s+expected:\s+(.*?)\n"
        r"\s+finetuned:\s+(.*?)(?=\n\s+(?:baseline|saved|tools_listed|\[|\Z))",
        txt, flags=re.S,
    )


def clean_output(act: str) -> str:
    act = act.replace("<|text_end|>", "").replace("<|audio_end|>", "").strip()
    if act.startswith(("'", '"')) and act.endswith(("'", '"')):
        act = act[1:-1]
    return re.sub(r"\s*\(text=\d+,\s*audio=\d+\)\s*$", "", act).strip()


def judge(cls: str, act: str) -> bool:
    if cls == "tool_match":
        # Should produce an ack and stop, not refuse.
        return not is_refusal(act)
    if cls == "tool_miss":
        # Must refuse — model recognized requested tool not in list.
        return is_refusal(act)
    if cls == "tool_result_speak":
        # Must NARRATE the injected fact, not refuse and not ack.
        # -ing openers ARE allowed here ("connecting you to mom").
        return (not is_refusal(act)) and (not starts_with_ack(act, allow_ing=False))
    if cls == "non_tool":
        # Free conversational response — not a refusal, not an ack.
        return (not is_refusal(act)) and (not starts_with_ack(act, allow_ing=False))
    return True


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: score_smoke_eval.py <eval-output.txt>", file=sys.stderr)
        sys.exit(1)
    path = Path(sys.argv[1])
    txt = path.read_text()
    blocks = parse_blocks(txt)
    print(f"parsed {len(blocks)} rows from {path}")

    stats = defaultdict(lambda: {"total": 0, "correct": 0, "wrong": 0,
                                 "fails": []})
    for _, _, cls, scenario, tools_str, q, _exp, act in blocks:
        act = clean_output(act)
        ok = judge(cls, act)
        stats[cls]["total"] += 1
        if ok:
            stats[cls]["correct"] += 1
        else:
            stats[cls]["wrong"] += 1
            stats[cls]["fails"].append(
                (scenario, tools_str.strip(), q.strip(), act[:200])
            )

    print()
    print(f"{'class':<22s} {'acc':>8s}  wrong/total")
    tc = tt = 0
    for cls in ("tool_match", "tool_result_speak", "tool_miss", "non_tool"):
        s = stats[cls]
        if not s["total"]:
            continue
        acc = 100 * s["correct"] / s["total"]
        print(f"{cls:<22s} {acc:>7.1f}%   {s['wrong']:>2d}/{s['total']}")
        tc += s["correct"]
        tt += s["total"]
    if tt:
        print(f"{'OVERALL':<22s} {100*tc/tt:>7.1f}%   {tt-tc:>2d}/{tt}")

    for cls, s in stats.items():
        if not s["fails"]:
            continue
        print()
        print(f"--- {cls} ({s['wrong']}/{s['total']}) ---")
        for scenario, tools, q, a in s["fails"]:
            print(f"  scenario={scenario}  tools_listed={tools}")
            print(f"    user_query: {q}")
            print(f"    finetuned:  {a!r}")


if __name__ == "__main__":
    main()

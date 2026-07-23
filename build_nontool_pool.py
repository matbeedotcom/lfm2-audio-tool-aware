"""
One-time setup — pull DailyDialog from HF datasets, filter out
utterances that mention any of the 20 tool keywords (or obvious
related verbs), and write the surviving pool to a local JSON file
that ``synth_dataset.py`` reads at generation time.

The filter is intentionally aggressive: we'd rather throw away
borderline lines than train the LoRA on "non_tool" examples that
actually look like tool requests. DailyDialog has ~88k utterances —
losing half is still plenty.

Output: ``tools/lfm2_tool_aware/non_tool_queries.json``
    {
      "source": "daily_dialog",
      "filter_keywords": [...],
      "count": <N>,
      "queries": ["...", ...]
    }

Run once:
    python tools/lfm2_tool_aware/build_nontool_pool.py
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

logger = logging.getLogger("build_nontool_pool")


# Tool keywords drawn from synth_dataset.py's 20 scenarios plus
# obvious related verbs / nouns. Use word-boundary matching so we
# don't filter every line containing "play" inside "playful" etc.
TOOL_KEYWORDS = [
    # weather
    "weather", "forecast", "temperature", "raining", "snowing",
    "sunny", "cloudy", "humid", "celsius", "fahrenheit",
    # alarm / timer / reminder
    "alarm", "timer", "remind",
    # calendar
    "calendar", "appointment", "schedule", "meeting",
    # music
    "music", "song", "playlist", "spotify",
    # news
    "headlines", "headline",
    # search
    "google", "search",
    # maps / traffic / transport
    "directions", "navigate", "route", "uber", "lyft",
    # translate
    "translate", "translation",
    # stocks
    "stock", "stocks", "shares", "nasdaq",
    # sports
    "scoreboard",
    # recipe
    "recipe", "ingredients",
    # iot
    "thermostat", "smart lights", "smart light",
    # email
    "inbox",
    # call
    "dial",
    # shopping
    "amazon order",
]

# Minimum query length in words (filter junk like "yeah", "?") and
# max length kept short — real voice-assistant chitchat is usually a
# few words, and short queries mean short audio → fast TTS + fast
# self-distillation in stage 3.5. Bumped MIN_WORDS to 3 in v4 to drop
# bare-fragment context replies like "Spring." / "650 Yuan." that
# v3 surfaced as false-refusal failures.
MIN_WORDS = 3
MAX_WORDS = 10


# Context-fragment patterns (added v4). These match DailyDialog turns
# that are CONTEXT-DEPENDENT REPLIES to prior turns, not standalone
# voice-assistant queries. Examples that fooled v3:
#   "About 6:00 ."       (reply to "What time?")
#   "About fifteen minutes ." (reply to "How long?")
#   "650 Yuan ."         (reply to "How much?")
#   "Spring ."           (reply to "What season?")
# No model can classify these as chitchat-vs-tool without the
# conversation context. Dropping them removes ~5-10% of the pool but
# cleans up the worst non_tool failure mode.

_CONTEXT_FRAGMENTS = [
    # "About <quantity/time>": reply to "when/how-long/how-much".
    re.compile(r"^\s*about\s+\d", re.IGNORECASE),
    re.compile(r"^\s*about\s+(a\s+few|fifteen|twenty|thirty|forty|fifty|"
               r"sixty|ninety)\b", re.IGNORECASE),
    # Bare quantity + unit + period: "650 Yuan.", "5 dollars.", etc.
    re.compile(r"^\s*\d+\s+\w+\s*\.\s*$"),
    # Single noun fragment: "Spring.", "Coffee.", "Yes.", "Maybe."
    re.compile(r"^\s*\w+\s*\.\s*$"),
    # Bare time reply: "At 6:00.", "At noon."
    re.compile(r"^\s*at\s+(\d|noon|night|sunset|sunrise|midnight)",
               re.IGNORECASE),
    # "Around X" quantity reply.
    re.compile(r"^\s*around\s+\d", re.IGNORECASE),
]


def _tool_pattern() -> re.Pattern:
    """Compile a single regex that matches any tool keyword as a word."""
    words = [re.escape(k) for k in TOOL_KEYWORDS]
    return re.compile(r"\b(" + "|".join(words) + r")\b", re.IGNORECASE)


# Common English verbs (proxy: turns that contain none of these are
# usually fragments). Conservative list — only the most frequent
# auxiliaries + a handful of content verbs. False negatives (real
# chitchat that doesn't contain one of these) are accepted — it's
# better to keep the pool clean than to over-include.
_VERB_WORDS = re.compile(
    r"\b(is|am|are|was|were|be|been|being|"
    r"have|has|had|having|"
    r"do|does|did|doing|"
    r"can|could|will|would|should|shall|may|might|must|"
    r"go|goes|going|went|gone|"
    r"come|comes|coming|came|"
    r"get|gets|getting|got|"
    r"take|takes|taking|took|taken|"
    r"make|makes|making|made|"
    r"see|sees|seeing|saw|seen|"
    r"know|knows|knowing|knew|known|"
    r"think|thinks|thinking|thought|"
    r"say|says|saying|said|"
    r"want|wants|wanting|wanted|"
    r"like|likes|liking|liked|love|loves|loved|"
    r"need|needs|needing|needed|"
    r"feel|feels|feeling|felt|"
    r"work|works|working|worked|"
    r"live|lives|living|lived|"
    r"try|tries|trying|tried|"
    r"believe|believes|hope|hopes|hoping|hoped|"
    r"talk|talks|talking|talked|"
    r"give|gives|giving|gave|given|"
    r"hear|hears|hearing|heard|"
    r"let|lets|letting|"
    r"eat|eats|eating|ate|drink|drinks|drinking|drank|"
    r"agree|agrees|agreed|disagree|"
    r"happen|happens|happening|happened|"
    r"glad|sorry|nice|good|great|bad|"
    r"miss|missed|enjoy|enjoyed|guess|guessed|wonder|wondering)\b",
    re.IGNORECASE,
)


def is_clean_chitchat(text: str, tool_re: re.Pattern) -> bool:
    """Return True if `text` looks like a non-tool conversational turn."""
    if not text or not text.strip():
        return False
    t = text.strip()

    # Length window.
    n_words = len(t.split())
    if n_words < MIN_WORDS or n_words > MAX_WORDS:
        return False

    # Drop anything containing a tool keyword.
    if tool_re.search(t):
        return False

    # Drop turns that look like commands ("turn off…", "set…", "play…",
    # "find…", "call…") — first verb is a strong tool-intent signal.
    first_word = t.split()[0].lower().rstrip(",.!?:;")
    if first_word in {
        "turn", "set", "play", "find", "look", "call", "send",
        "schedule", "book", "buy", "order", "dial", "translate",
        "search", "remind", "wake",
    }:
        return False

    # Drop context-dependent reply fragments (v4).
    if any(p.search(t) for p in _CONTEXT_FRAGMENTS):
        return False

    # Require at least one common verb-like word — drops noun-phrase
    # fragments that the unit/single-noun regexes above might miss.
    if not _VERB_WORDS.search(t):
        return False

    # ASCII only — keeps TTS happy and avoids polluting the audio set
    # with characters Kokoro mispronounces.
    if not t.isascii():
        return False

    return True


# Parquet-native mirror of DailyDialog on HF Hub. The canonical
# `li2017dailydialog/daily_dialog` ships as a script-based loader,
# which `datasets>=3.0` no longer supports. This mirror is parquet
# and works out of the box.
DAILY_DIALOG_HF_REPO = "pixelsandpointers/daily_dialog_w_turn_templates"


def load_daily_dialog() -> list[str]:
    """Fetch parquet-mirrored DailyDialog from HF and flatten dialogs."""
    from datasets import load_dataset
    logger.info("loading %s from HuggingFace…", DAILY_DIALOG_HF_REPO)
    ds = load_dataset(DAILY_DIALOG_HF_REPO, split="train")
    logger.info("columns: %s, n_rows: %d", ds.column_names, len(ds))

    utterances: list[str] = []
    # `pixelsandpointers/daily_dialog_w_turn_templates` is structured
    # as adjacent turn pairs: 'first' (prompt) + 'second' (response).
    # We want both as standalone utterances since either can serve as
    # a user turn into a voice assistant.
    if {"first", "second"}.issubset(ds.column_names):
        for row in ds:
            for col in ("first", "second"):
                line = (row.get(col) or "").strip()
                if line:
                    utterances.append(line)
    else:
        # Fallback for mirrors that ship a single dialog column.
        candidates = ("dialog", "dialogues", "utterances", "text", "turns")
        col = next((c for c in candidates if c in ds.column_names), None)
        if col is None:
            raise RuntimeError(
                f"no recognised dialog column among {ds.column_names!r}"
            )
        for row in ds:
            val = row[col]
            if isinstance(val, list):
                for line in val:
                    line = (line or "").strip()
                    if line:
                        utterances.append(line)
            elif isinstance(val, str):
                for turn in val.split("__eou__"):
                    turn = turn.strip()
                    if turn:
                        utterances.append(turn)
    logger.info("collected %d raw utterances", len(utterances))
    return utterances


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path,
                    default=Path("tools/lfm2_tool_aware/non_tool_queries.json"))
    ap.add_argument("--max", type=int, default=5000,
                    help="cap on the final pool size (default: 5000). "
                         "More than enough to cover any reasonable run.")
    ap.add_argument("--seed", type=int, default=0,
                    help="rng seed for the down-sampling")
    args = ap.parse_args()

    raw = load_daily_dialog()
    tool_re = _tool_pattern()
    filtered = [t for t in raw if is_clean_chitchat(t, tool_re)]
    logger.info("after filter: %d utterances", len(filtered))

    # Dedupe (DailyDialog has many near-duplicates like "OK." / "OK.")
    seen: set[str] = set()
    unique: list[str] = []
    for t in filtered:
        key = t.lower().rstrip(",.!?:;").strip()
        if key in seen:
            continue
        seen.add(key)
        unique.append(t)
    logger.info("after dedupe: %d utterances", len(unique))

    # Down-sample for tractability + deterministic ordering.
    import random
    rng = random.Random(args.seed)
    rng.shuffle(unique)
    unique = unique[: args.max]
    logger.info("final pool: %d utterances", len(unique))

    payload = {
        "source": "daily_dialog (HuggingFace)",
        "filter_keywords": TOOL_KEYWORDS,
        "min_words": MIN_WORDS,
        "max_words": MAX_WORDS,
        "count": len(unique),
        "queries": unique,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    logger.info("wrote %s (%d queries)", args.out, len(unique))


if __name__ == "__main__":
    main()

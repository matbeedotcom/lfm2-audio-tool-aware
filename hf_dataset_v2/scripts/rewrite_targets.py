"""
Stage 2 of the lfm2-tool-aware dataset pipeline.

Reads JSONL emitted by synth_dataset.py and rewrites `tool_match` rows'
`target_text` to briefly reference what the user actually asked about,
using a small LFM2-family chat model. Other classes are passed through
untouched — their targets are already query-aware (`general`,
`chitchat`) or query-agnostic by design (`tool_miss`).

## Opener preservation (why this isn't just LFM2TextNode.process)

Instructing the LLM to "preserve the opener style of the current
acknowledgement" via the system prompt does not work — even
LFM2.5-1.2B-Instruct flattens >90% of rewrites to "i'll …" regardless
of the template's actual opener. That destroys the natural diversity
of the templates ("let me …", "one sec, …", "got it, …", bare
present-continuous, etc.) and would teach the LoRA a stilted vocabulary.

We force opener preservation at generation time instead:

  1. Extract the opener prefix from the original template
     (e.g. "let me", "one sec,", "playing", "got it,").
  2. Build the chat as system + user + assistant("<opener>") and call
     the tokenizer with `continue_final_message=True`, so the model
     generates a continuation of the partial assistant turn.
  3. Final rewrite = opener + continuation. The opener is structurally
     locked in; only the verb/object phrase is LLM-generated.

This is why we depend on transformers directly here rather than
LFM2TextNode.process() — that wrapper always treats the assistant
turn as starting from scratch.

Rewrites are cached on disk by sha256(user_query | original_target | opener).

Usage:
  python rewrite_targets.py \\
      --in  sample_v0.jsonl \\
      --out sample_v0.rewritten.jsonl \\
      --rewriter-model LiquidAI/LFM2.5-1.2B-Instruct \\
      --limit 20          # cap calls for a smoke test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger("rewrite_targets")

REWRITER_SYSTEM_PROMPT = (
    "You rewrite short voice-assistant acknowledgements so they briefly "
    "mention what the user actually asked about.\n\n"
    "Rules:\n"
    "- The action has NOT happened yet when this is spoken. Use FUTURE "
    "intent or PRESENT CONTINUOUS. NEVER past tense or completed action — "
    "bad: 'alarm set.', 'reminder created.', 'lights off.'. Good: "
    "'setting your alarm.', \"i'll add that reminder.\", 'turning off "
    "the lights.'\n"
    "- One short phrase, first-person, under 12 words. No quotes, no "
    "preface, no explanation, no follow-up question. End with a period.\n"
    "- Do NOT invent details the user did not provide (no invented times, "
    "places, or amounts).\n"
    "- The first word(s) of your reply are fixed for you (assistant turn "
    "is pre-seeded). Just continue naturally from there.\n"
)


# ── Opener extraction ────────────────────────────────────────────────
#
# Maps a template's leading words to the verbatim opener we will lock
# in as the assistant-turn prefix. Order matters — longest patterns
# first so "one sec," is matched before any shorter "one" prefix.

# Use \b (word boundary) rather than \s+ for the trailing match so the
# patterns hit both "on it, X" and "on it." — the second form is a
# valid complete template (used for short scenario acks like
# iot_lights "on it.") and was silently producing opener="" before.
_OPENER_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^one\s+sec[,]?\b", re.I),  "one sec,"),
    (re.compile(r"^got\s+it[,]?\b",   re.I), "got it,"),
    (re.compile(r"^on\s+it[,]?\b",    re.I), "on it,"),
    (re.compile(r"^sure[,]?\b",       re.I), "sure,"),
    (re.compile(r"^okay[,]?\b",       re.I), "okay,"),
    (re.compile(r"^alright[,]?\b",    re.I), "alright,"),
    (re.compile(r"^let\s+me\b",       re.I), "let me"),
    (re.compile(r"^i['’]ll\b",        re.I), "i'll"),
    (re.compile(r"^i['’]m\b",         re.I), "i'm"),
]

# Bare present-continuous (e.g. "setting", "checking", "playing",
# "dialing", "turning") — grab the first -ing word as the opener.
_BARE_CONTINUOUS = re.compile(r"^([a-z]+ing)\b", re.I)


def extract_opener(template: str) -> str:
    """Return the lowercase opener prefix to lock in for this rewrite.

    Falls back to "" when no recognised pattern matches — in that case
    the rewriter generates freely (rare in practice since
    `synth_dataset.py`'s ACKS cover only the patterns above).
    """
    t = template.strip()
    for pat, opener in _OPENER_PATTERNS:
        if pat.match(t):
            return opener
    m = _BARE_CONTINUOUS.match(t)
    if m:
        return m.group(1).lower()
    return ""


# ── Output cleaning ───────────────────────────────────────────────────


_QUOTE_CHARS = "\"'“”‘’`"


def clean_rewrite(text: str, fallback: str) -> str:
    """
    Normalise a raw rewrite into a single short phrase.

    The opener is already locked in by prefix injection, so we mostly
    police continuation hygiene here: trim quotes, drop the LLM's
    self-explainers, kill obvious answer-style outputs (colon, non-
    ascii), and ensure the phrase ends with a sentence terminator.
    """
    if not text:
        return fallback

    # First non-empty line.
    for line in text.splitlines():
        line = line.strip()
        if line:
            text = line
            break
    else:
        return fallback

    text = re.sub(r"^\s*(rewrite|answer|response|a)\s*:\s*", "", text, flags=re.I)

    while len(text) >= 2 and text[0] in _QUOTE_CHARS and text[-1] in _QUOTE_CHARS:
        text = text[1:-1].strip()

    text = text.strip().lower()
    if not text:
        return fallback

    if len(text.split()) > 15:
        return fallback
    if "?" in text:
        return fallback
    if ":" in text:
        return fallback
    if not text.isascii():
        return fallback
    if text.startswith((
        "user ", "the user", "i think", "here is", "here's",
        "this is", "one,", "one:",
    )):
        return fallback

    if not text.endswith((".", "!", "…")):
        text = text + "."

    return text


# ── Caching ──────────────────────────────────────────────────────────


def cache_key(query: str, current: str, opener: str) -> str:
    h = hashlib.sha256()
    h.update(query.encode("utf-8"))
    h.update(b"|")
    h.update(current.encode("utf-8"))
    h.update(b"|")
    h.update(opener.encode("utf-8"))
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
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


# ── Rewriter (transformers direct, with prefix injection) ────────────


class Rewriter:
    """LFM2-family chat model wrapped for opener-forced rewriting."""

    def __init__(
        self,
        model_id: str,
        device: str,
        max_new_tokens: int,
        temperature: float,
        system_prompt: str = REWRITER_SYSTEM_PROMPT,
    ) -> None:
        logger.info("loading rewriter %r on %s", model_id, device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=dtype
        ).to(device).eval()
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt

    def rewrite(self, query: str, current: str, opener: str) -> str:
        user_msg = (
            f"query: '{query}'\n"
            f"current: '{current}'\n"
            "Rewrite the acknowledgement to briefly mention what the user "
            "asked about, while keeping the opener style of 'current'."
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": user_msg},
        ]
        if opener:
            messages.append({"role": "assistant", "content": opener})
            cfm = True
        else:
            cfm = False

        encoded = self.tokenizer.apply_chat_template(
            messages,
            continue_final_message=cfm,
            add_generation_prompt=(not cfm),
            return_tensors="pt",
        )
        # transformers 5.x returns BatchEncoding for some tokenizers and
        # a bare tensor for others — handle both (mirrors lfm2_text.py).
        if hasattr(encoded, "data") and isinstance(encoded.data, dict):
            inputs = {k: v.to(self.device) for k, v in encoded.items()}
        elif isinstance(encoded, dict):
            inputs = {k: v.to(self.device) for k, v in encoded.items()}
        else:
            inputs = {"input_ids": encoded.to(self.device)}

        if inputs["input_ids"].dim() == 1:
            inputs["input_ids"] = inputs["input_ids"].unsqueeze(0)
        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0, input_len:]
        continuation = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        if opener:
            joined = (opener + " " + continuation).strip() if continuation else opener
            # The continuation can start with a space-eating token; normalise
            # any double spaces / extra punctuation.
            joined = re.sub(r"\s+", " ", joined)
            return joined
        return continuation

    def close(self) -> None:
        del self.model
        del self.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rewriter = Rewriter(
        model_id=args.rewriter_model,
        device=device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    rewrites_called = 0
    rewrites_cached = 0
    rewrites_rejected = 0
    out_rows: list[dict] = []

    try:
        for row in rows:
            if row.get("class") != "tool_match":
                out_rows.append(row)
                continue

            if args.limit is not None and rewrites_called >= args.limit:
                out_rows.append(row)
                continue

            query = row["user_query"]
            original = row["target_text"]
            opener = extract_opener(original)
            key = cache_key(query, original, opener)

            if key in cache:
                rewritten = cache[key]
                rewrites_cached += 1
            else:
                raw = rewriter.rewrite(query, original, opener)
                rewritten = clean_rewrite(raw, fallback=original)
                if rewritten == original:
                    rewrites_rejected += 1
                cache[key] = rewritten
                rewrites_called += 1
                if rewrites_called % 10 == 0:
                    save_cache(cache_path, cache)
                    logger.info(
                        "progress: called=%d cached=%d rejected=%d",
                        rewrites_called, rewrites_cached, rewrites_rejected,
                    )

            new_row = dict(row)
            new_row["target_text_template"] = original
            new_row["target_text"] = rewritten
            new_row["target_text_opener"] = opener
            out_rows.append(new_row)

    finally:
        save_cache(cache_path, cache)
        rewriter.close()

    payload = "\n".join(
        json.dumps(r, ensure_ascii=False) for r in out_rows
    ) + "\n"
    args.out.write_text(payload, encoding="utf-8")

    logger.info(
        "wrote %s — total=%d called=%d cached=%d rejected_fallback=%d",
        args.out, len(out_rows), rewrites_called, rewrites_cached, rewrites_rejected,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", type=Path, required=True,
                    help="input jsonl (from synth_dataset.py)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output jsonl with rewritten tool_match targets")
    ap.add_argument("--cache", type=Path, default=None,
                    help="cache file (default: <out>.cache.json)")
    ap.add_argument("--rewriter-model", default="LiquidAI/LFM2.5-1.2B-Instruct",
                    help="HF repo for the rewriter LLM")
    ap.add_argument("--device", default=None,
                    help="device override (cuda | cuda:0 | cpu). Auto if unset.")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="sampling temperature. 0 = greedy. Higher = more "
                         "varied continuations.")
    ap.add_argument("--limit", type=int, default=None,
                    help="max LLM calls (per run, ignoring cache hits) for testing")
    args = ap.parse_args()

    run(args)


if __name__ == "__main__":
    main()

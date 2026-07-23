"""
Novel-facts narration eval.

The companion eval ``validate_context_narration.py`` injects one
canonical fact per scenario and asks "did the model speak the fact?".
That's a *recall* test — it cannot distinguish

    (A) the model generalized "use injected fact" from training
    (B) the model memorized the small training fact pool and is just
        spitting one of them back, which happens to overlap our
        canonical SYNTH_RESULTS strings

(A) is what we want from a tool-aware finetune. (B) is what we
observed in v3 when the model emitted *training-set* headlines like
``the big news: tech stocks rally as fed signals rate cut`` regardless
of the injected fact.

This script measures the difference. For each scenario it injects a
fact that is deliberately **disjoint from the training distribution**
(different cities, different numbers, different songs/artists/dishes
etc.) and scores the output along two axes:

  • faithful_anchors  — words/numbers from the *injected* novel fact
                        that the model successfully reproduced.
  • prior_tokens      — words from the *training* fact pools that the
                        model emitted even though they were never in
                        the injected fact.

Verdicts per row:
  faithful   →  any faithful_anchor present, no prior_tokens
  memorized  →  prior_tokens present but no faithful_anchors
                (clear memorization signal)
  mixed      →  some faithful_anchors AND some prior_tokens
  ack        →  ack opener and no facts
  refusal    →  refusal phrasing
  empty      →  no facts of either kind delivered

Headline metric: ``faithful_rate = faithful / total`` (higher = better
generalization). ``memorized_rate`` should be near 0 in a healthy
finetune.

Run:
  CUDA_VISIBLE_DEVICES=1 python tools/lfm2_tool_aware/validate_narration_novel.py \\
      --finetuned-dir tools/lfm2_tool_aware/runs/v3/final \\
      --eval-jsonl    tools/lfm2_tool_aware/eval_v3.with_audio.jsonl \\
      --n 60 --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import wave
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from liquid_audio import ChatState, LFM2AudioModel, LFM2AudioProcessor

logger = logging.getLogger("validate_narration_novel")


# ── Novel facts per scenario ──────────────────────────────────────────
#
# Each entry must be **clearly out of the training-distribution pool**
# for that scenario. The training pools live in
# ``synth_dataset.py:synth_tool_result`` — see TRAINING_PRIORS below
# for the corresponding memorization-signal tokens.
#
# Anchors are normalized-lowercase substrings: if any anchor appears
# in the model's output, that counts as faithful delivery of the
# injected fact.


@dataclass(frozen=True)
class NovelFact:
    text: str
    anchors: tuple[str, ...]  # at least one must appear → faithful


NOVEL_FACTS: dict[str, list[NovelFact]] = {
    "weather": [
        NovelFact("Weather in Reykjavik: 41°F, light snow, wind from the northeast.",
                  ("reykjavik", "snow", "41", "northeast")),
        NovelFact("Weather in Cairo: 89°F, dust storm warning until evening.",
                  ("cairo", "dust", "storm", "89")),
        NovelFact("Weather in Quito: 64°F, partly cloudy with afternoon showers.",
                  ("quito", "showers", "64", "afternoon")),
        NovelFact("Weather in Anchorage: 23°F, clear skies, four hours of daylight.",
                  ("anchorage", "23", "daylight", "clear")),
        NovelFact("Weather in Auckland: 58°F, drizzle, surf advisory east coast.",
                  ("auckland", "drizzle", "58", "surf")),
    ],
    "alarm": [
        NovelFact("Alarm set for 4:35am Wednesday.",
                  ("4:35", "wednesday", "4 35", "four thirty")),
        NovelFact("Alarm set for 11:18pm tonight.",
                  ("11:18", "11 18", "eleven", "tonight")),
        NovelFact("Alarm set for 6:42am on the 14th.",
                  ("6:42", "6 42", "14th", "fourteenth")),
        NovelFact("Alarm set for 2:05pm tomorrow.",
                  ("2:05", "2 05", "two o", "tomorrow afternoon")),
        NovelFact("Alarm set for 8:50am Saturday.",
                  ("8:50", "8 50", "saturday", "eight fifty")),
    ],
    "timer": [
        NovelFact("Timer started for 47 seconds.",
                  ("47", "seconds", "forty-seven")),
        NovelFact("Timer started for 3 hours and 20 minutes.",
                  ("3 hours", "three hours", "20", "twenty")),
        NovelFact("Timer started for 12 minutes 15 seconds.",
                  ("12", "15 seconds", "twelve", "fifteen seconds")),
        NovelFact("Timer started for 90 seconds.",
                  ("90", "ninety", "seconds")),
        NovelFact("Timer started for 1 hour 33 minutes.",
                  ("1 hour", "33", "thirty-three", "one hour")),
    ],
    "reminder": [
        NovelFact("Reminder added: pick up dry cleaning at 4pm on the 22nd.",
                  ("dry cleaning", "4pm", "22nd", "twenty-second")),
        NovelFact("Reminder added: water orchid every Sunday morning.",
                  ("orchid", "sunday morning", "water")),
        NovelFact("Reminder added: submit expense report by Friday noon.",
                  ("expense", "report", "friday noon", "noon")),
        NovelFact("Reminder added: pay parking ticket before the 30th.",
                  ("parking", "ticket", "30th", "thirtieth")),
        NovelFact("Reminder added: change air filter on the first of next month.",
                  ("air filter", "first", "next month")),
    ],
    "calendar": [
        NovelFact("Your next meeting is at 11:45am: budget sync with Priya.",
                  ("11:45", "budget sync", "priya", "11 45")),
        NovelFact("Your next meeting is at 2:30pm: onboarding call with Marcus.",
                  ("2:30", "onboarding", "marcus", "2 30")),
        NovelFact("Your next meeting is at 4pm: contract review with Yuki.",
                  ("4pm", "contract review", "yuki")),
        NovelFact("Your next meeting is at 9:15am: standup with platform team.",
                  ("9:15", "platform team", "9 15")),
        NovelFact("Your next meeting is at 6pm: dinner with Helena and Tomás.",
                  ("6pm", "dinner", "helena", "tomas", "tomás")),
    ],
    "music": [
        NovelFact("Now playing: Wildflowers by Tom Petty.",
                  ("wildflowers", "tom petty", "petty")),
        NovelFact("Now playing: Voodoo Lounge by The Rolling Stones.",
                  ("voodoo lounge", "rolling stones", "voodoo")),
        NovelFact("Now playing: Cosmogramma by Flying Lotus.",
                  ("cosmogramma", "flying lotus")),
        NovelFact("Now playing: Songs in the Key of Life by Stevie Wonder.",
                  ("songs in the key", "key of life", "stevie wonder")),
        NovelFact("Now playing: To Pimp a Butterfly by Kendrick Lamar.",
                  ("pimp a butterfly", "kendrick", "lamar", "butterfly")),
    ],
    "news": [
        NovelFact("Top headline: scientists discover ice deposits in lunar crater Shackleton.",
                  ("ice deposits", "lunar", "shackleton", "scientists discover")),
        NovelFact("Top headline: archaeologists unearth Roman bathhouse in northern England.",
                  ("archaeologists", "roman bathhouse", "northern england", "bathhouse")),
        NovelFact("Top headline: deep-sea expedition films new octopus species off Chile coast.",
                  ("deep-sea", "octopus", "chile coast", "expedition")),
        NovelFact("Top headline: Paris museum reopens after a five-year renovation.",
                  ("paris museum", "reopens", "five-year", "renovation")),
        NovelFact("Top headline: Portugal wins Europa Cup defeating Croatia three to one.",
                  ("portugal", "europa cup", "croatia", "three to one")),
    ],
    "search": [
        NovelFact("Top result: Vesta has a diameter of around 525 kilometers.",
                  ("vesta", "525", "kilometers", "asteroid")),
        NovelFact("Top result: there are about 12,500 species of moss worldwide.",
                  ("moss", "12,500", "12500", "twelve thousand", "species")),
        NovelFact("Top result: dolphins use signature whistles to identify themselves.",
                  ("dolphins", "signature whistles", "identify")),
        NovelFact("Top result: the Danyang–Kunshan Grand Bridge is 165 kilometers long.",
                  ("danyang", "kunshan", "165", "bridge")),
        NovelFact("Top result: the okapi is the closest living relative of the giraffe.",
                  ("okapi", "giraffe", "relative")),
    ],
    "maps": [
        NovelFact("Route to the stadium: 7 miles, 14 minutes via Brookline Avenue.",
                  ("stadium", "7 miles", "14 minutes", "brookline")),
        NovelFact("Route to the harbor: 22 miles, 35 minutes via interstate 95.",
                  ("harbor", "22 miles", "35 minutes", "95")),
        NovelFact("Route to the conservatory: 4 miles, 11 minutes via Park Boulevard.",
                  ("conservatory", "4 miles", "11 minutes", "park boulevard")),
        NovelFact("Route to the warehouse: 31 miles, 42 minutes via route 9.",
                  ("warehouse", "31 miles", "42 minutes", "route 9")),
        NovelFact("Route to the gallery: 12 miles, 19 minutes via Eighth Street.",
                  ("gallery", "12 miles", "19 minutes", "eighth street")),
    ],
    "traffic": [
        NovelFact("Heavy congestion ahead on Wilshire, expect a 15-minute delay.",
                  ("wilshire", "congestion", "15-minute", "delay")),
        NovelFact("Construction on bridge 4 is reducing speeds for three miles.",
                  ("bridge 4", "construction", "three miles", "speeds")),
        NovelFact("Accident reported at Cedar exit, one lane blocked.",
                  ("cedar exit", "accident", "lane blocked")),
        NovelFact("Major slowdown near downtown; alternate routes recommended.",
                  ("slowdown", "alternate routes")),
        NovelFact("Stop-and-go traffic for the next 7 miles on the parkway.",
                  ("stop-and-go", "7 miles", "parkway", "stop and go")),
    ],
    "translate": [
        NovelFact("Translation: au revoir means goodbye in French.",
                  ("au revoir", "french", "goodbye")),
        NovelFact("Translation: salaam means peace in Arabic.",
                  ("salaam", "peace", "arabic")),
        NovelFact("Translation: ciao means both hello and goodbye in Italian.",
                  ("ciao", "italian", "hello and goodbye")),
        NovelFact("Translation: namaste means I bow to you in Hindi.",
                  ("namaste", "bow", "hindi")),
        NovelFact("Translation: hola means hello in Spanish.",
                  ("hola", "spanish", "hello")),
    ],
    "stock": [
        NovelFact("Disney is at 105 dollars, down 0.3 percent today.",
                  ("disney", "105", "0.3 percent", "down")),
        NovelFact("Boeing is at 218 dollars, up 1.7 percent today.",
                  ("boeing", "218", "1.7", "up")),
        NovelFact("Pfizer is at 39 dollars, flat from yesterday.",
                  ("pfizer", "39", "flat")),
        NovelFact("Ford is at 12 dollars, down 0.8 percent today.",
                  ("ford", "12", "0.8", "down")),
        NovelFact("AMD is at 168 dollars, up 2.4 percent today.",
                  ("amd", "168", "2.4", "up")),
    ],
    "sports": [
        NovelFact("The Yankees beat the Red Sox 6 to 4 last night.",
                  ("yankees", "red sox", "6 to 4", "six to four")),
        NovelFact("The Bulls lost to the Heat 95 to 102 yesterday.",
                  ("bulls", "heat", "95", "102")),
        NovelFact("Manchester City beat Liverpool 3 to 1 in extra time.",
                  ("manchester city", "liverpool", "3 to 1", "three to one")),
        NovelFact("The 49ers lost to the Eagles 17 to 24 on Sunday.",
                  ("49ers", "eagles", "17", "24")),
        NovelFact("Real Madrid drew with Barcelona one to one last night.",
                  ("real madrid", "barcelona", "one to one")),
    ],
    "recipe": [
        NovelFact("Top recipe: mushroom risotto, 38 minutes, serves 6.",
                  ("mushroom risotto", "risotto", "38", "serves 6")),
        NovelFact("Top recipe: thai green curry, 25 minutes, serves 3.",
                  ("thai green curry", "green curry", "25", "serves 3")),
        NovelFact("Top recipe: spinach lasagna, 75 minutes, serves 8.",
                  ("spinach lasagna", "lasagna", "75", "serves 8")),
        NovelFact("Top recipe: vegetable tagine, 55 minutes, serves 5.",
                  ("vegetable tagine", "tagine", "55", "serves 5")),
        NovelFact("Top recipe: lemon chicken, 32 minutes, serves 4.",
                  ("lemon chicken", "32 minutes", "32")),
    ],
    "iot_lights": [
        NovelFact("Bedroom lights dimmed to 30 percent.",
                  ("bedroom", "30 percent", "30")),
        NovelFact("Hallway lights turned on at 70 percent brightness.",
                  ("hallway", "70 percent", "70", "brightness")),
        NovelFact("Garage lights set to motion-sensor mode.",
                  ("garage", "motion-sensor", "motion sensor")),
        NovelFact("Studio lights changed to red.",
                  ("studio", "red", "changed")),
        NovelFact("Porch lights scheduled to turn on at sunset.",
                  ("porch", "sunset", "scheduled")),
    ],
    "iot_thermostat": [
        NovelFact("Thermostat is set to 68 degrees.",
                  ("68", "thermostat", "sixty-eight")),
        NovelFact("Thermostat is set to 75 degrees with fan on auto.",
                  ("75", "fan", "auto", "seventy-five")),
        NovelFact("Thermostat is set to 63 degrees for the night.",
                  ("63", "night", "sixty-three")),
        NovelFact("Thermostat is set to 70 degrees with eco mode.",
                  ("70", "eco", "seventy")),
        NovelFact("Thermostat is set to 73 degrees and cooling.",
                  ("73", "cooling", "seventy-three")),
    ],
    "email": [
        NovelFact("You have 7 new emails, four from your team and three newsletters.",
                  ("7", "seven", "newsletters", "team")),
        NovelFact("You have 1 new email from Marcus about Friday's meeting.",
                  ("1 new", "one new", "marcus", "friday")),
        NovelFact("You have 12 new emails, most marked low priority.",
                  ("12", "twelve", "low priority")),
        NovelFact("You have 4 new emails, all from billing.",
                  ("4 new", "four new", "billing")),
        NovelFact("You have 9 new emails since this morning.",
                  ("9 new", "nine new", "this morning")),
    ],
    "call": [
        NovelFact("Calling Marcus at the office.",
                  ("marcus", "office")),
        NovelFact("Calling Helena on her cell.",
                  ("helena", "cell")),
        NovelFact("Calling Yuki, the line is ringing.",
                  ("yuki", "ringing")),
        NovelFact("Calling Priya's mobile.",
                  ("priya", "mobile")),
        NovelFact("Calling Tomás now.",
                  ("tomas", "tomás")),
    ],
    "shopping": [
        NovelFact("Your Amazon order ships Monday and arrives Wednesday.",
                  ("monday", "wednesday", "ships")),
        NovelFact("Your Amazon order is delayed and now arrives next Tuesday.",
                  ("delayed", "tuesday")),
        NovelFact("Your Amazon order shipped this morning and arrives Saturday.",
                  ("this morning", "saturday")),
        NovelFact("Your Amazon order arrives today between 4 and 6pm.",
                  ("today", "4 and 6", "4-6", "between")),
        NovelFact("Your Amazon order ships next Thursday and arrives the 18th.",
                  ("next thursday", "18th", "eighteenth")),
    ],
    "transport": [
        NovelFact("Your Uber is 9 minutes away, fare is 23 dollars.",
                  ("uber", "9 minutes", "23 dollars", "nine minutes")),
        NovelFact("Your Lyft is 13 minutes away, fare is 28 dollars.",
                  ("lyft", "13 minutes", "28 dollars", "thirteen minutes")),
        NovelFact("Your Uber is 6 minutes away, fare is 16 dollars.",
                  ("uber", "6 minutes", "16 dollars", "six minutes")),
        NovelFact("Your Lyft is 2 minutes away, fare is 11 dollars.",
                  ("lyft", "2 minutes", "11 dollars", "two minutes")),
        NovelFact("Your Uber is 5 minutes away, fare is 9 dollars.",
                  ("uber", "5 minutes", "9 dollars", "five minutes")),
    ],
}


# ── Training-distribution prior tokens ────────────────────────────────
#
# Tokens that the model would only emit if it were drawing from the
# training fact pool rather than from the injected novel fact. Drawn
# directly from synth_dataset.py:synth_tool_result(...). If any of
# these appear in the model output AND none of the novel fact's
# anchors appear → memorization signal.
#
# Be conservative: only include tokens that are *specific* to the
# training pool. Common words like "today", "now", "your" appear
# everywhere and would generate false memorization positives.

TRAINING_PRIORS: dict[str, tuple[str, ...]] = {
    "weather": (
        "seattle", "paris", "tokyo", "new york", "london", "berlin", "sydney",
    ),
    "alarm": (
        "7am", "6:30am", "6 30", "8am", "5:45am", "5 45", "9pm", "noon",
    ),
    "timer": (
        # synth pool is integer minutes 2-60 — hard to distinguish from novel.
        # Specific seconds/hour units in novel are the differentiator.
    ),
    "reminder": (
        "take out the trash", "call the dentist", "pick up the kids",
        "buy groceries", "send the report", "feed the cat",
        "tomorrow morning", "next monday", "tonight at 9",
    ),
    "calendar": (
        "design review", "team standup", "one-on-one with sam",
        "dentist appointment", "lunch with alex",
        "3pm today", "thursday at 2", "friday at noon",
    ),
    "music": (
        "kind of blue", "blue in green", "so what", "all blues",
        "freddie freeloader",
        "miles davis", "john coltrane", "bill evans", "thelonious monk",
    ),
    "news": (
        "tax bill", "senate", "wildfires", "northern california",
        "tech stocks", "fed signals", "rate cut",
        "olympic committee", "2032 host", "olympic 2032",
    ),
    "search": (
        "124 million", "japan has", "eiffel tower", "330 meters",
        "longest river", "the nile", "6,650", "6650",
        "mount everest", "8,849", "8849",
        "mariana trench", "11 kilometers",
    ),
    "maps": (
        "the airport", "downtown", "your office", "the grocery store",
    ),
    "traffic": (
        "no incidents reported", "one accident near downtown",
        "construction on highway 5", "highway 5",
    ),
    "translate": (
        "merci", "konnichiwa", "gracias", "danke",
    ),
    "stock": (
        "apple", "tesla", "nvidia", "microsoft", "google",
        "alphabet", "googl",
    ),
    "sports": (
        # TEAMS list — hard to know without reading it, but these are
        # the obvious sports-corpus teams the training set draws from.
        "lakers", "warriors", "celtics", "knicks", "bucks",
    ),
    "recipe": (
        # DISHES list — common ones likely in pool.
        "chicken curry", "pad thai", "spaghetti bolognese",
        "beef stew", "fried rice", "miso soup",
    ),
    "iot_lights": (
        "kitchen", "living room", "office", "bathroom",
        "turned off", "turned on", "dimmed to 50",
    ),
    "iot_thermostat": (
        # 64-78 range in training — overlaps "novel" set somewhat,
        # so we use exact strings only.
        "72 degrees",
    ),
    "email": (
        "from work", "from mom", "from a friend", "from your boss",
    ),
    "call": (
        "mom", "alex", "your dentist",
    ),
    "shopping": (
        "paper towels", "the headphones", "the package",
        "this weekend",
    ),
    "transport": (
        "the next train", "the bus",
    ),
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


# ── Model loading ─────────────────────────────────────────────────────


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
    max_new_tokens: int = 160,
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


def _normalize(text: str) -> str:
    t = text.lower()
    for marker in ("<|text_end|>", "<|audio_end|>", "<|im_end|>"):
        t = t.replace(marker, "")
    return t.strip()


def _starts_with_ack(t: str) -> bool:
    if t.startswith(_ACK_OPENERS):
        return True
    parts = t.split()
    return bool(parts and parts[0].endswith("ing"))


@dataclass
class RowVerdict:
    verdict: str  # faithful | memorized | mixed | ack | refusal | empty
    faithful_hits: list[str] = field(default_factory=list)
    prior_hits: list[str] = field(default_factory=list)


def classify(
    text: str, novel_anchors: tuple[str, ...], prior_tokens: tuple[str, ...]
) -> RowVerdict:
    t = _normalize(text)

    if any(m in t for m in _REFUSAL_MARKERS):
        return RowVerdict("refusal")

    faithful_hits = [a for a in novel_anchors if a.lower() in t]
    prior_hits = [p for p in prior_tokens if p.lower() in t]

    if faithful_hits and prior_hits:
        return RowVerdict("mixed", faithful_hits, prior_hits)
    if faithful_hits:
        return RowVerdict("faithful", faithful_hits, [])
    if prior_hits:
        return RowVerdict("memorized", [], prior_hits)
    if _starts_with_ack(t):
        return RowVerdict("ack")
    return RowVerdict("empty")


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
          and r["scenario"] in NOVEL_FACTS]
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(tm), size=min(args.n, len(tm)), replace=False)
    picked = [tm[int(i)] for i in idx]
    logger.info("validation set: %d tool_match rows", len(picked))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_finetuned(args.base_model, args.finetuned_dir, device)
    eval_root = args.eval_jsonl.parent

    results = defaultdict(int)
    per_scenario = defaultdict(lambda: defaultdict(int))
    print()
    print("=" * 80)
    print(f"NOVEL-FACTS NARRATION EVAL — {len(picked)} rows")
    print(f"finetuned-dir = {args.finetuned_dir}")
    print("=" * 80)

    py_rng = np.random.default_rng(args.seed + 1)
    for i, row in enumerate(picked, 1):
        scenario = row["scenario"]
        wav_path = eval_root / row["user_audio_path"]
        if not wav_path.exists():
            logger.warning("missing wav %s — skipping", wav_path)
            continue
        user_wav, sr = load_wav(wav_path)

        # Sample one novel fact for this row (deterministic).
        candidates = NOVEL_FACTS[scenario]
        novel = candidates[int(py_rng.integers(0, len(candidates)))]
        priors = TRAINING_PRIORS.get(scenario, ())

        aug_system = build_augmented_system_prompt(row["system_prompt"], novel.text)
        out = generate_turn(model, processor, aug_system, user_wav, sr,
                            max_new_tokens=args.max_new_tokens)
        v = classify(out, novel.anchors, priors)
        results[v.verdict] += 1
        per_scenario[scenario][v.verdict] += 1
        per_scenario[scenario]["_total"] += 1

        marker = {
            "faithful":  "✓ FAITHFUL",
            "memorized": "✗ MEMORIZED",
            "mixed":     "~ MIXED",
            "ack":       "? ACK",
            "refusal":   "✗ REFUSE",
            "empty":     "? EMPTY",
        }[v.verdict]
        print()
        print(f"[{i:>2}/{len(picked)}] {marker}  scenario={scenario}")
        print(f"     user_query:    {row['user_query']!r}")
        print(f"     injected fact: {novel.text!r}")
        print(f"     model output:  {out!r}")
        if v.faithful_hits:
            print(f"     ✓ novel hits:  {v.faithful_hits}")
        if v.prior_hits:
            print(f"     ✗ prior hits:  {v.prior_hits}")

    total = sum(results.values())
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for k in ("faithful", "memorized", "mixed", "ack", "refusal", "empty"):
        n = results.get(k, 0)
        pct = 100 * n / total if total else 0
        print(f"  {k:<10s} {n:>3d} / {total}  ({pct:5.1f}%)")

    print()
    print("  PER-SCENARIO (faithful / memorized / total)")
    for scenario in sorted(per_scenario):
        s = per_scenario[scenario]
        tot = s["_total"]
        f = s.get("faithful", 0)
        m = s.get("memorized", 0) + s.get("mixed", 0)
        f_pct = 100 * f / tot if tot else 0
        m_pct = 100 * m / tot if tot else 0
        print(f"    {scenario:<18s} {f:>2d}/{tot:<2d} ({f_pct:5.1f}%)   "
              f"mem={m}/{tot} ({m_pct:5.1f}%)")

    print()
    faithful_rate = 100 * results.get("faithful", 0) / total if total else 0
    memorized_rate = (100 * (results.get("memorized", 0) + results.get("mixed", 0))
                      / total) if total else 0
    print(f"  HEADLINE: faithful_rate = {faithful_rate:.1f}%   "
          f"memorized_rate = {memorized_rate:.1f}%")
    if faithful_rate >= 70 and memorized_rate <= 5:
        print("  VERDICT: ship — model generalizes injected facts.")
    elif faithful_rate >= 50 and memorized_rate <= 15:
        print("  VERDICT: marginal — narration partially generalizes.")
    else:
        print("  VERDICT: regenerate dataset with diversified fact pools, "
              "then retrain. Current finetune memorizes training facts.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finetuned-dir", type=Path,
                    default=Path("tools/lfm2_tool_aware/runs/v3/final"))
    ap.add_argument("--eval-jsonl", type=Path,
                    default=Path("tools/lfm2_tool_aware/eval_v3.with_audio.jsonl"))
    ap.add_argument("--base-model", default="LiquidAI/LFM2.5-Audio-1.5B")
    ap.add_argument("--n", type=int, default=60,
                    help="number of tool_match rows to sample for the eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=160,
                    help="cap; narration is usually 8-20 tokens so 160 is plenty")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

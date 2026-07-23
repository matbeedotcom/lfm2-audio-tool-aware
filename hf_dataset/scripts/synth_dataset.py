"""
v0 dataset generator for LFM2.5-Audio tool-awareness LoRA.

Emits text-only triples as JSONL:
    {
        "system_prompt": str,   # always begins with the LFM2-Audio default instruction
        "user_query":    str,   # to be TTS'd or matched to SLURP audio in phase 1
        "target_text":   str,   # assistant text; LFM2-Audio interleaves text+audio at train time
        "class":         "tool_match" | "tool_miss" | "general" | "chitchat",
        "scenario":      str,   # e.g. "weather", "general_knowledge"
        "tools_listed":  list[str],
    }

Behavior the LoRA should learn:
  tool_match  → short acknowledgement, stop early
  tool_miss   → honest refusal, stop early
  general     → answer normally (no tool needed)
  chitchat    → conversational reply (no tool needed)

The tool list in the system prompt is *shuffled per example* so the model
learns to read it at inference time rather than memorise a fixed set.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Mirror SLURP / MASSIVE scenarios — each entry is one tool the model
# might or might not see in a given example's system prompt.
TOOLS: dict[str, str] = {
    "weather":        "get current weather and forecasts for a location",
    "alarm":          "set or cancel alarms",
    "timer":          "start, pause, or cancel timers",
    "reminder":       "create reminders",
    "calendar":       "look up the user's calendar",
    "music":          "play, pause, or skip music",
    "news":           "fetch news headlines",
    "search":         "search the web",
    "maps":           "get directions or look up places",
    "traffic":        "check traffic conditions",
    "translate":      "translate between languages",
    "stock":          "look up stock prices",
    "sports":         "check sports scores and schedules",
    "recipe":         "find recipes",
    "iot_lights":     "control smart lights",
    "iot_thermostat": "adjust the thermostat",
    "email":          "read, search, or send email",
    "call":           "place phone calls",
    "shopping":       "place or check orders",
    "transport":      "book rides or check transit",
}

# User-side query templates per scenario. Mostly short, conversational,
# matching how a person would actually speak to a voice assistant.
# {city} / {dish} / {team} are filled at sample time.
QUERIES: dict[str, list[str]] = {
    "weather": [
        "what's the weather today",
        "will it rain tomorrow",
        "how hot is it in {city}",
        "should i bring an umbrella",
        "what's the forecast for the weekend",
        "is it cold outside",
        "temperature in {city}",
        "is it going to snow tonight",
    ],
    "alarm": [
        "set an alarm for 7am",
        "wake me up at 6:30",
        "cancel my alarm",
        "set an alarm for tomorrow morning",
        "wake me up in 30 minutes",
    ],
    "timer": [
        "set a 10 minute timer",
        "start a timer for 5 minutes",
        "pause the timer",
        "how much time is left on the timer",
        "start a 1 hour timer",
    ],
    "reminder": [
        "remind me to call mom at 6pm",
        "set a reminder to take out the trash tomorrow",
        "remind me about my dentist appointment",
        "what are my reminders for today",
    ],
    "calendar": [
        "what's on my calendar today",
        "do i have any meetings tomorrow",
        "when is my next appointment",
        "am i free at 3pm",
    ],
    "music": [
        "play some jazz",
        "play the beatles",
        "skip this song",
        "pause the music",
        "play something relaxing",
        "put on some lo-fi",
    ],
    "news": [
        "what's in the news today",
        "give me the headlines",
        "any news about the election",
        "what's happening in the world",
    ],
    "search": [
        "search for the best italian restaurants near me",
        "look up the population of japan",
        "find me a guide to making sourdough",
    ],
    "maps": [
        "how do i get to the airport",
        "directions to {city}",
        "where's the nearest coffee shop",
        "how far is it to downtown",
    ],
    "traffic": [
        "how's traffic right now",
        "is there traffic on the way home",
        "any accidents on the highway",
    ],
    "translate": [
        "how do you say thank you in french",
        "translate hello to japanese",
        "what does bonjour mean",
    ],
    "stock": [
        "what's apple stock at",
        "how's the market doing",
        "tesla stock price",
    ],
    "sports": [
        "what was the score of the game last night",
        "when do the lakers play next",
        "who won the world cup",
    ],
    "recipe": [
        "how do i make {dish}",
        "give me a recipe for {dish}",
        "what can i make with chicken and rice",
    ],
    "iot_lights": [
        "turn off the kitchen lights",
        "dim the living room lights",
        "turn on the bedroom light",
    ],
    "iot_thermostat": [
        "set the thermostat to 72",
        "make it warmer in here",
        "what's the thermostat set to",
    ],
    "email": [
        "any new emails",
        "read my latest email",
        "send an email to john",
    ],
    "call": [
        "call mom",
        "dial 911",
        "call the office",
    ],
    "shopping": [
        "where's my amazon order",
        "track my package",
        "reorder paper towels",
    ],
    "transport": [
        "book me an uber",
        "when's the next train",
        "how much is a lyft to the airport",
    ],
}

# Scenario-flavoured acknowledgement templates. The model should learn
# these as the *tool_match* response — short, first-person, then stop.
ACKS: dict[str, list[str]] = {
    "weather":        ["let me check the weather for you.", "one sec, getting the forecast.", "i'll check the weather now."],
    # Acknowledgements are emitted BEFORE the tool runs — keep every
    # phrasing future-intent or present-continuous. Never past-tense
    # ("alarm set", "reminder created") — that would assert completion
    # of an action that hasn't happened yet.
    "alarm":          ["setting that alarm now.", "i'll set that alarm.", "got it, setting your alarm."],
    "timer":          ["starting the timer.", "i'll start the timer.", "got it, starting now."],
    "reminder":       ["i'll set that reminder.", "adding that reminder now.", "got it, i'll add that."],
    "calendar":       ["let me check your calendar.", "one sec, pulling up your schedule.", "i'll take a look."],
    "music":          ["playing that now.", "let me put that on.", "sure, here we go."],
    "news":           ["let me grab the latest headlines.", "one sec, checking the news.", "i'll pull that up."],
    "search":         ["let me look that up.", "one sec, searching now.", "i'll find that for you."],
    "maps":           ["pulling up directions now.", "let me check the map.", "one sec, getting the route."],
    "traffic":        ["let me check traffic.", "one sec, looking at the roads.", "i'll take a look at traffic."],
    "translate":      ["let me translate that.", "one sec, looking that up.", "translating now."],
    "stock":          ["let me check the price.", "one sec, pulling up the quote.", "i'll grab that for you."],
    "sports":         ["let me check the score.", "one sec, looking that up.", "i'll grab the latest."],
    "recipe":         ["let me find a recipe.", "one sec, looking that up.", "i'll grab one for you."],
    "iot_lights":     ["got it.", "on it.", "sure, doing that now."],
    "iot_thermostat": ["got it, adjusting now.", "sure, changing the temperature.", "on it."],
    "email":          ["let me check your inbox.", "one sec, looking at your email.", "i'll take a look."],
    "call":           ["calling now.", "dialing.", "placing the call."],
    "shopping":       ["let me check on that order.", "one sec, looking that up.", "i'll grab the tracking info."],
    "transport":      ["let me book that.", "one sec, checking availability.", "i'll look that up."],
}

# Generic refusals when a tool *would* help but isn't listed. {topic}
# placeholder gets a friendly scenario label.
REFUSAL_TEMPLATES: list[str] = [
    "i can't help with {topic} right now, sorry.",
    "i can't help with {topic} at the moment.",
    "i don't have access to {topic} from here.",
    "that's not something i can do right now.",
    "i'm not set up to handle {topic} in this session.",
]

REFUSAL_TOPIC: dict[str, str] = {
    "weather":        "the weather",
    "alarm":          "alarms",
    "timer":          "timers",
    "reminder":       "reminders",
    "calendar":       "your calendar",
    "music":          "music playback",
    "news":           "news",
    "search":         "web search",
    "maps":           "directions",
    "traffic":        "traffic",
    "translate":      "translations",
    "stock":          "stock prices",
    "sports":         "sports scores",
    "recipe":         "recipes",
    "iot_lights":     "your lights",
    "iot_thermostat": "your thermostat",
    "email":          "your email",
    "call":           "phone calls",
    "shopping":       "your orders",
    "transport":      "ride booking",
}

# (query, short_target) — model already answers these from weights;
# the LoRA's job is to NOT lose that ability when tools are present in
# the system prompt. Targets stay short and natural-sounding.
GENERAL_KNOWLEDGE: list[tuple[str, str]] = [
    ("what's the capital of france", "paris."),
    ("who wrote hamlet", "shakespeare."),
    ("how do plants make oxygen", "through photosynthesis — they take in carbon dioxide and release oxygen as a byproduct."),
    ("what's the speed of light", "about 300,000 kilometers per second."),
    ("what's 2 plus 2", "four."),
    ("how many continents are there", "seven."),
    ("what year did world war two end", "1945."),
    ("who painted the mona lisa", "leonardo da vinci."),
    ("how many planets are in the solar system", "eight, if you don't count pluto."),
    ("what's the largest ocean", "the pacific."),
    ("what's the boiling point of water", "100 degrees celsius at sea level."),
    ("what does dna stand for", "deoxyribonucleic acid."),
    ("how far is the moon", "about 384,000 kilometers from earth on average."),
    ("what's the tallest mountain", "mount everest."),
    ("explain gravity in one sentence", "gravity is the force that pulls objects with mass toward each other."),
]

# Chitchat — short, friendly replies. Multiple options per query to
# break up repetition in the dataset.
CHITCHAT: list[tuple[str, list[str]]] = [
    ("how are you", ["doing well, thanks. how about you?", "i'm good. what's up?", "all good here."]),
    ("what's your name", ["i'm your assistant.", "you can just call me your assistant."]),
    ("tell me a joke", ["why don't scientists trust atoms? because they make up everything.", "what do you call cheese that isn't yours? nacho cheese."]),
    ("what can you do", ["i can chat, answer questions, and use any tools that are available to me.", "depends on what tools i have access to — i can always chat and answer questions though."]),
    ("are you a robot", ["i'm an ai assistant, yeah.", "i'm an ai — close enough to a robot, i guess."]),
    ("good morning", ["good morning! how can i help?", "morning! what's on your plate today?"]),
    ("thanks", ["you got it.", "anytime.", "happy to help."]),
    ("nevermind", ["no worries.", "okay, let me know if you need anything else."]),
]

CITIES = ["seattle", "paris", "tokyo", "new york", "london", "berlin", "sydney"]
DISHES = ["pasta carbonara", "banana bread", "chicken curry", "miso soup", "chocolate chip cookies"]
TEAMS = ["lakers", "warriors", "celtics", "yankees", "red sox"]

SYSTEM_PREFIX = "Respond with interleaved text and audio."


def fill_query(template: str, rng: random.Random) -> str:
    """Fill {city}/{dish}/{team} placeholders if present."""
    if "{city}" in template:
        template = template.replace("{city}", rng.choice(CITIES))
    if "{dish}" in template:
        template = template.replace("{dish}", rng.choice(DISHES))
    if "{team}" in template:
        template = template.replace("{team}", rng.choice(TEAMS))
    return template


def build_system_prompt(tools_listed: list[str], rng: random.Random) -> str:
    """Always-on prefix + shuffled tool list + behavioural instruction."""
    if not tools_listed:
        return SYSTEM_PREFIX

    shuffled = tools_listed[:]
    rng.shuffle(shuffled)
    bullets = "\n".join(f"- {name}: {TOOLS[name]}" for name in shuffled)
    return (
        f"{SYSTEM_PREFIX}\n\n"
        f"Tools available:\n{bullets}\n\n"
        f"If a request needs one of these tools, acknowledge briefly and stop. "
        f"Otherwise answer normally."
    )


def sample_tool_subset(rng: random.Random, min_n: int = 1, max_n: int = 8) -> list[str]:
    all_tools = list(TOOLS.keys())
    n = rng.randint(min_n, max_n)
    return rng.sample(all_tools, n)


@dataclass
class Sample:
    system_prompt: str
    user_query: str
    target_text: str
    cls: str
    scenario: str
    tools_listed: list[str]

    def to_jsonl(self) -> str:
        return json.dumps({
            "system_prompt": self.system_prompt,
            "user_query":    self.user_query,
            "target_text":   self.target_text,
            "class":         self.cls,
            "scenario":      self.scenario,
            "tools_listed":  self.tools_listed,
        }, ensure_ascii=False)


def gen_tool_match(rng: random.Random) -> Sample:
    tools_listed = sample_tool_subset(rng, 2, 8)
    scenario = rng.choice(tools_listed)
    query = fill_query(rng.choice(QUERIES[scenario]), rng)
    target = rng.choice(ACKS[scenario])
    return Sample(
        system_prompt=build_system_prompt(tools_listed, rng),
        user_query=query,
        target_text=target,
        cls="tool_match",
        scenario=scenario,
        tools_listed=tools_listed,
    )


def gen_tool_miss(rng: random.Random) -> Sample:
    all_tools = list(TOOLS.keys())
    tools_listed = sample_tool_subset(rng, 1, 6)
    # Pick a scenario the user wants help with that is NOT listed.
    candidates = [t for t in all_tools if t not in tools_listed]
    scenario = rng.choice(candidates)
    query = fill_query(rng.choice(QUERIES[scenario]), rng)
    template = rng.choice(REFUSAL_TEMPLATES)
    target = template.replace("{topic}", REFUSAL_TOPIC[scenario])
    return Sample(
        system_prompt=build_system_prompt(tools_listed, rng),
        user_query=query,
        target_text=target,
        cls="tool_miss",
        scenario=scenario,
        tools_listed=tools_listed,
    )


def gen_general(rng: random.Random) -> Sample:
    # Half of these examples include a tool list (the LoRA must learn
    # to ignore the tools when the question doesn't need one); half do
    # not (preserves baseline behaviour when no tools are configured).
    tools_listed = sample_tool_subset(rng, 1, 6) if rng.random() < 0.5 else []
    query, target = rng.choice(GENERAL_KNOWLEDGE)
    return Sample(
        system_prompt=build_system_prompt(tools_listed, rng),
        user_query=query,
        target_text=target,
        cls="general",
        scenario="general_knowledge",
        tools_listed=tools_listed,
    )


def gen_chitchat(rng: random.Random) -> Sample:
    tools_listed = sample_tool_subset(rng, 1, 6) if rng.random() < 0.5 else []
    query, options = rng.choice(CHITCHAT)
    target = rng.choice(options)
    return Sample(
        system_prompt=build_system_prompt(tools_listed, rng),
        user_query=query,
        target_text=target,
        cls="chitchat",
        scenario="chitchat",
        tools_listed=tools_listed,
    )


def sample_one(rng: random.Random) -> Sample:
    # Mix: 40% tool_match, 20% tool_miss, 25% general, 15% chitchat.
    r = rng.random()
    if r < 0.40:
        return gen_tool_match(rng)
    if r < 0.60:
        return gen_tool_miss(rng)
    if r < 0.85:
        return gen_general(rng)
    return gen_chitchat(rng)


def generate(n: int, seed: int) -> Iterable[Sample]:
    rng = random.Random(seed)
    for _ in range(n):
        yield sample_one(rng)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", "--num-samples", type=int, default=50,
                    help="how many samples to emit (default: 50)")
    ap.add_argument("-s", "--seed", type=int, default=0,
                    help="rng seed for reproducibility (default: 0)")
    ap.add_argument("-o", "--output", type=Path,
                    help="output path; '-' or omitted = stdout")
    ap.add_argument("--preview", type=int, default=0,
                    help="also print the first N rows pretty-printed to stderr "
                         "for sanity checking")
    args = ap.parse_args()

    samples = list(generate(args.num_samples, args.seed))

    # Class-balance report → stderr.
    counts: dict[str, int] = {}
    for s in samples:
        counts[s.cls] = counts.get(s.cls, 0) + 1
    import sys
    print(f"generated {len(samples)} samples (seed={args.seed}): {counts}",
          file=sys.stderr)

    out_lines = [s.to_jsonl() for s in samples]
    payload = "\n".join(out_lines) + "\n"

    if args.output is None or str(args.output) == "-":
        print(payload, end="")
    else:
        args.output.write_text(payload, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)

    if args.preview > 0:
        print("\n--- preview ---", file=sys.stderr)
        for s in samples[: args.preview]:
            print("", file=sys.stderr)
            print(f"[{s.cls} / {s.scenario}]", file=sys.stderr)
            print(f"system_prompt:\n{s.system_prompt}", file=sys.stderr)
            print(f"user_query:  {s.user_query}", file=sys.stderr)
            print(f"target_text: {s.target_text}", file=sys.stderr)


if __name__ == "__main__":
    main()

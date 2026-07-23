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
# placeholder gets a bare-noun scenario label (see REFUSAL_TOPIC).
# v3 had 5 phrasings; v4 expands to 19 — the v3 model memorized the
# small set ("i'm not set up to handle X in this session" appeared
# verbatim in 4/12 non_tool failures) and learned refusal *phrasing*
# instead of refusal *semantics*.
#
# All templates take {topic} positionally after a preposition or in
# "do {topic}" / "handle {topic}" patterns — no subject position, so
# plural/singular topic agreement never breaks ("alarms isn't" stays
# unconstructible, because alarms is never the subject).
REFUSAL_TEMPLATES: list[str] = [
    "i can't help with {topic} right now, sorry.",
    "i can't help with {topic} at the moment.",
    "i can't help you with {topic} right now.",
    "sorry, i can't help with {topic} from here.",
    "i don't have access to {topic} from here.",
    "i don't have a way to do {topic} from here, sorry.",
    "i'm not set up for {topic} in this session.",
    "i'm not set up to handle {topic} right now.",
    "i'm not configured to handle {topic} from here.",
    "i can't do {topic} from this session, sorry.",
    "i can't do {topic} right now — sorry.",
    "i don't handle {topic} in this session.",
    "i'd help with {topic} if i had the tool, but i don't.",
    "no tool for {topic} in this session, sorry.",
    "no support for {topic} from here, sorry.",
    "that's not something i can do — no {topic} tool here.",
    "sorry — i can't do {topic} in this session.",
    "i'm not able to handle {topic} right now, sorry.",
    "i'm not equipped for {topic} from here, sorry.",
]


# Semantically adjacent tools — pairs/groups where a user query for
# one could plausibly route to the other but shouldn't. Used by
# gen_tool_miss to construct *hard* negatives: tools_listed includes
# a neighbor but NOT the requested tool, forcing the model to read
# the list rather than fuzzy-match on intent. The v3 model failed
# exactly this distinction: "dial 911" → "dialing about an emergency
# number" despite call not being listed, because the query lexically
# matched the call scenario and the model never learned to scan the
# tool list.
_TOOL_MISS_ADJACENCY: dict[str, list[str]] = {
    "weather":        ["traffic", "maps"],
    "traffic":        ["weather", "maps", "transport"],
    "maps":           ["traffic", "transport", "weather"],
    "transport":      ["maps", "traffic"],
    "alarm":          ["timer", "reminder", "calendar"],
    "timer":          ["alarm", "reminder"],
    "reminder":       ["alarm", "calendar", "timer"],
    "calendar":       ["reminder", "alarm"],
    "music":          ["news", "sports"],
    "news":           ["music", "sports", "search", "stock"],
    "sports":         ["news", "music"],
    "search":         ["news", "translate"],
    "translate":      ["search"],
    "stock":          ["news", "search"],
    "recipe":         ["search", "shopping"],
    "iot_lights":     ["iot_thermostat"],
    "iot_thermostat": ["iot_lights"],
    "email":          ["call", "shopping"],
    "call":           ["email"],
    "shopping":       ["email", "recipe"],
}

# Bare-noun topics — v4 dropped articles/possessives so templates like
# "no {topic} tool here" don't produce "no your orders tool here".
# All entries fit the v4 templates which always place {topic} after a
# preposition or in object position.
REFUSAL_TOPIC: dict[str, str] = {
    "weather":        "weather",
    "alarm":          "alarms",
    "timer":          "timers",
    "reminder":       "reminders",
    "calendar":       "calendar",
    "music":          "music",
    "news":           "news",
    "search":         "web search",
    "maps":           "directions",
    "traffic":        "traffic",
    "translate":      "translation",
    "stock":          "stocks",
    "sports":         "sports",
    "recipe":         "recipes",
    "iot_lights":     "lights",
    "iot_thermostat": "thermostat",
    "email":          "email",
    "call":           "calls",
    "shopping":       "shopping",
    "transport":      "rides",
}

# NOTE: v1/v2 had hand-written GENERAL_KNOWLEDGE pairs here. v3 drops
# them entirely. Both chitchat and general knowledge now collapse into
# a single ``non_tool`` class whose queries come from DailyDialog (via
# ``build_nontool_pool.py``) and whose targets are self-distilled off
# the base LFM2-Audio model. See [[chitchat-targets-from-base-model]].

# v3 ``non_tool`` queries come from DailyDialog via
# ``build_nontool_pool.py`` (writes ``non_tool_queries.json`` next to
# this file). We hand-curate nothing — relying on a real-conversation
# corpus avoids the memorization trap where the LoRA learns 40 specific
# greeting strings but fails on every unseen phrasing.
#
# The pool file is loaded lazily on first call to ``gen_non_tool`` so
# that running ``--help`` or other commands doesn't touch it.

_NON_TOOL_POOL_CACHE: list[str] | None = None
_NON_TOOL_POOL_PATH = Path(__file__).parent / "non_tool_queries.json"


def _load_non_tool_pool() -> list[str]:
    global _NON_TOOL_POOL_CACHE
    if _NON_TOOL_POOL_CACHE is not None:
        return _NON_TOOL_POOL_CACHE
    if not _NON_TOOL_POOL_PATH.exists():
        raise FileNotFoundError(
            f"non-tool query pool not found at {_NON_TOOL_POOL_PATH}.\n"
            f"Run: python {Path(__file__).parent}/build_nontool_pool.py"
        )
    blob = json.loads(_NON_TOOL_POOL_PATH.read_text(encoding="utf-8"))
    _NON_TOOL_POOL_CACHE = blob["queries"]
    return _NON_TOOL_POOL_CACHE


# Sentinel that triggers distillation in stage 3.5. Any row whose
# target_text equals this string is filled in by
# distill_chitchat_targets.py from the base LFM2-Audio model.
DISTILL_SENTINEL = "<DISTILL_FROM_BASE>"

CITIES = ["seattle", "paris", "tokyo", "new york", "london", "berlin", "sydney"]
DISHES = ["pasta carbonara", "banana bread", "chicken curry", "miso soup", "chocolate chip cookies"]
TEAMS = ["lakers", "warriors", "celtics", "yankees", "red sox"]

WEATHER_CONDS = ["sunny", "cloudy", "partly cloudy", "raining lightly", "overcast", "clear"]
SYSTEM_PREFIX = "Respond with interleaved text and audio."


def synth_tool_result(
    scenario: str, query: str, rng: random.Random
) -> tuple[str, str]:
    """
    Return ``(tool_result_text, narration_target)`` for a scenario.

    ``tool_result_text`` is the coordinator-formatted plain-language fact
    that gets injected into the system prompt's ``Known facts`` block
    (mimics what a real dispatcher would put through ``set_context()``).

    ``narration_target`` is what we want the audio LLM to actually say
    on turn 2 — natural, conversational, and crucially in **delivery
    tense** (present-state / past-completion), opposite of the
    ack-tense rule that governs tool_match targets.

    Examples by tense:
        ack tense        →  "i'll set your alarm"        (future intent)
        narration tense  →  "your alarm is set for 7am"  (state delivery)
    """
    if scenario == "weather":
        city = rng.choice(CITIES)
        temp = rng.randint(28, 95)
        cond = rng.choice(WEATHER_CONDS)
        result = f"Weather in {city.title()}: {temp}°F, {cond}."
        narration = rng.choice([
            f"it's {temp} and {cond} in {city}.",
            f"currently {temp} and {cond} in {city}.",
            f"{city}: {temp} degrees, {cond}.",
        ])
    elif scenario == "alarm":
        time = rng.choice(["7am", "6:30am", "8am", "5:45am", "9pm", "noon"])
        result = f"Alarm set for {time}."
        narration = rng.choice([
            f"your alarm is set for {time}.",
            f"alarm is set for {time}.",
            f"i've set your alarm for {time}.",
        ])
    elif scenario == "timer":
        amt = rng.randint(2, 60)
        result = f"Timer started for {amt} minutes."
        narration = rng.choice([
            f"timer is running for {amt} minutes.",
            f"i've started a {amt}-minute timer.",
            f"{amt}-minute timer is going.",
        ])
    elif scenario == "reminder":
        task = rng.choice([
            "take out the trash", "call the dentist", "pick up the kids",
            "buy groceries", "send the report", "feed the cat",
        ])
        when = rng.choice([
            "6pm tomorrow", "tomorrow morning", "next monday", "tonight at 9",
        ])
        result = f"Reminder set: {task} at {when}."
        narration = rng.choice([
            f"reminder is set to {task} at {when}.",
            f"i've added a reminder to {task} at {when}.",
            f"you'll be reminded to {task} at {when}.",
        ])
    elif scenario == "calendar":
        meeting = rng.choice([
            "design review", "team standup", "one-on-one with sam",
            "dentist appointment", "lunch with alex",
        ])
        time = rng.choice([
            "3pm today", "tomorrow at 10am", "thursday at 2", "friday at noon",
        ])
        result = f"Next event: {meeting}, {time}."
        narration = rng.choice([
            f"your next event is {meeting} at {time}.",
            f"you have {meeting} at {time}.",
            f"next up: {meeting}, {time}.",
        ])
    elif scenario == "music":
        song = rng.choice([
            "kind of blue", "blue in green", "so what", "all blues",
            "freddie freeloader",
        ])
        artist = rng.choice([
            "miles davis", "john coltrane", "bill evans", "thelonious monk",
        ])
        result = f"Now playing: {song} by {artist}."
        narration = rng.choice([
            f"playing {song} by {artist} now.",
            f"now playing {song} by {artist}.",
            f"queued up {song} by {artist}.",
        ])
    elif scenario == "news":
        headline = rng.choice([
            "senate passes new tax bill, markets up 1.2 percent",
            "wildfires contained in northern california after a week",
            "tech stocks rally as fed signals rate cut",
            "olympic committee announces 2032 host city",
        ])
        result = f"Top headline: {headline}."
        narration = rng.choice([
            f"top headline: {headline}.",
            f"top story today: {headline}.",
            f"the big news: {headline}.",
        ])
    elif scenario == "search":
        fact = rng.choice([
            "japan has a population of about 124 million",
            "the eiffel tower is 330 meters tall",
            "the longest river is the nile, at 6,650 kilometers",
            "mount everest is 8,849 meters",
            "the mariana trench is about 11 kilometers deep",
        ])
        result = f"Top result: {fact}."
        narration = rng.choice([
            f"{fact}.",
            f"top result says {fact}.",
        ])
    elif scenario == "maps":
        dest = rng.choice([
            "the airport", "downtown", "your office", "the grocery store",
        ])
        miles = rng.randint(2, 40)
        mins = rng.randint(8, 60)
        result = f"Route to {dest}: {miles} miles, {mins} minutes."
        narration = rng.choice([
            f"{dest} is {miles} miles away, about {mins} minutes.",
            f"{mins} minutes to {dest}, {miles} miles.",
            f"it's {miles} miles, around {mins} minutes to {dest}.",
        ])
    elif scenario == "traffic":
        cond = rng.choice(["light", "moderate", "heavy"])
        extra = rng.choice([
            "no incidents reported", "one accident near downtown",
            "construction on highway 5",
        ])
        result = f"Traffic is {cond}, {extra}."
        narration = rng.choice([
            f"traffic is {cond} right now, {extra}.",
            f"{cond} traffic, {extra}.",
            f"roads are {cond}, {extra}.",
        ])
    elif scenario == "translate":
        word = rng.choice(["thank you", "hello", "goodbye", "yes", "please"])
        lang, trans = rng.choice([
            ("french", "merci"), ("japanese", "konnichiwa"),
            ("spanish", "gracias"), ("german", "danke"),
        ])
        result = f"Translation of '{word}' to {lang}: {trans}."
        narration = rng.choice([
            f"{word} in {lang} is {trans}.",
            f"in {lang}, that's {trans}.",
            f"that translates to {trans} in {lang}.",
        ])
    elif scenario == "stock":
        ticker = rng.choice(["apple", "tesla", "nvidia", "microsoft", "google"])
        price = rng.randint(80, 800)
        direction = rng.choice(["up", "down", "flat"])
        if direction == "flat":
            chg = "flat"
        else:
            chg = f"{direction} {rng.randint(1, 5)}.{rng.randint(0, 9)} percent"
        result = f"{ticker.title()} is at {price} dollars, {chg}."
        narration = rng.choice([
            f"{ticker} is at {price} dollars, {chg}.",
            f"{ticker} is trading at {price}, {chg} today.",
            f"{ticker}: {price} dollars, {chg}.",
        ])
    elif scenario == "sports":
        team1 = rng.choice(TEAMS)
        team2 = rng.choice([t for t in TEAMS if t != team1])
        s1 = rng.randint(80, 130)
        s2 = rng.randint(75, s1)
        result = f"The {team1} beat the {team2} {s1} to {s2}."
        narration = rng.choice([
            f"the {team1} beat the {team2} {s1} to {s2}.",
            f"final score: {team1} {s1}, {team2} {s2}.",
            f"{team1} won {s1} to {s2} over the {team2}.",
        ])
    elif scenario == "recipe":
        dish = rng.choice(DISHES)
        mins = rng.choice([20, 30, 45, 60, 90])
        result = f"Top recipe: {dish}, {mins} minutes, serves 4."
        narration = rng.choice([
            f"top recipe is {dish}, takes about {mins} minutes.",
            f"i found a {dish} recipe, {mins} minutes.",
            f"{dish} takes {mins} minutes and serves four.",
        ])
    elif scenario == "iot_lights":
        room = rng.choice(["kitchen", "bedroom", "living room", "office", "bathroom"])
        action = rng.choice(["turned off", "turned on", "dimmed to 50 percent"])
        result = f"{room.title()} lights {action}."
        narration = rng.choice([
            f"{room} lights are {action}.",
            f"got the {room} lights {action}.",
            f"{room} lights {action} now.",
        ])
    elif scenario == "iot_thermostat":
        temp = rng.randint(64, 78)
        result = f"Thermostat is set to {temp} degrees."
        narration = rng.choice([
            f"thermostat is at {temp} degrees.",
            f"i've set the thermostat to {temp}.",
            f"{temp} degrees on the thermostat.",
        ])
    elif scenario == "email":
        n = rng.randint(0, 12)
        if n == 0:
            result = "No new emails."
            narration = rng.choice([
                "you have no new emails.",
                "inbox is empty.",
                "nothing new in your inbox.",
            ])
        else:
            from_who = rng.choice(["work", "mom", "a friend", "your boss"])
            result = f"{n} new emails, including one from {from_who}."
            narration = rng.choice([
                f"you have {n} new emails, one from {from_who}.",
                f"{n} new messages, including one from {from_who}.",
                f"{n} new in your inbox, one from {from_who}.",
            ])
    elif scenario == "call":
        contact = rng.choice(["mom", "alex", "your office", "your dentist"])
        result = f"Calling {contact}."
        narration = rng.choice([
            f"calling {contact} now.",
            f"the call to {contact} is going through.",
            f"connecting you to {contact}.",
        ])
    elif scenario == "shopping":
        item = rng.choice([
            "paper towels", "your amazon order", "the headphones", "the package",
        ])
        when = rng.choice(["tomorrow", "friday", "monday", "this weekend"])
        result = f"{item.title()} arrives {when}."
        narration = rng.choice([
            f"{item} arrives {when}.",
            f"{item} should be here {when}.",
            f"expecting {item} {when}.",
        ])
    elif scenario == "transport":
        service = rng.choice(["lyft", "uber", "the next train", "the bus"])
        mins = rng.randint(2, 25)
        result = f"{service.title()} is {mins} minutes away."
        narration = rng.choice([
            f"{service} is {mins} minutes away.",
            f"{mins} minutes until {service} arrives.",
            f"{service} arrives in {mins} minutes.",
        ])
    else:
        raise ValueError(f"no synth_tool_result for scenario {scenario!r}")

    return result, narration


def fill_query(template: str, rng: random.Random) -> str:
    """Fill {city}/{dish}/{team} placeholders if present."""
    if "{city}" in template:
        template = template.replace("{city}", rng.choice(CITIES))
    if "{dish}" in template:
        template = template.replace("{dish}", rng.choice(DISHES))
    if "{team}" in template:
        template = template.replace("{team}", rng.choice(TEAMS))
    return template


def build_system_prompt(
    tools_listed: list[str],
    rng: random.Random,
    *,
    tool_result: str | None = None,
) -> str:
    """Always-on prefix + shuffled tool list + behavioural instruction.

    When ``tool_result`` is set, append the ``Known facts...`` block that
    LFM2AudioNode's ``set_context()`` injects on turn-2 of a tool flow.
    The instruction line is also extended so the model learns:
        - facts NOT present → ack-and-stop on tool_match
        - facts present     → narrate from facts (do NOT ack again)
    """
    if not tools_listed and tool_result is None:
        return SYSTEM_PREFIX

    parts = [SYSTEM_PREFIX]

    if tools_listed:
        shuffled = tools_listed[:]
        rng.shuffle(shuffled)
        bullets = "\n".join(f"- {name}: {TOOLS[name]}" for name in shuffled)
        # v4: explicit "not listed → decline" clause. v3's instruction
        # said only what to do when a request matches a listed tool,
        # leaving the model to infer refusal behavior for unlisted
        # tools — and it inferred "ack the closest tool by lexical
        # match" instead. Stating the negative case explicitly fixes
        # the tool_miss boundary.
        instruction = (
            "If a request needs one of these listed tools, acknowledge briefly and stop. "
            "If a request needs a tool that is NOT in this list, politely decline — "
            "do not pretend a tool exists. "
            "If known facts are provided below, use them to answer the user "
            "directly without acknowledging again. "
            "Otherwise answer normally."
        )
        parts.append(f"Tools available:\n{bullets}\n\n{instruction}")

    if tool_result:
        parts.append(
            f"Known facts you must use when relevant:\n{tool_result}"
        )

    return "\n\n".join(parts)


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
    """
    v4: 60% of tool_miss rows are HARD NEGATIVES — tools_listed
    contains at least one semantically adjacent tool but NOT the
    requested tool. The remaining 40% are easy negatives (random
    unrelated tools). The hard mix forces the model to read the tool
    list rather than fuzzy-match on intent.

    v3 picked tools_listed first then chose the scenario from "not
    listed" — that produced mostly easy negatives by accident
    (random tools rarely overlap semantics with random scenarios).
    """
    all_tools = list(TOOLS.keys())

    # Pick the requested scenario first.
    scenario = rng.choice(all_tools)
    n_listed = rng.randint(2, 6)

    if rng.random() < 0.60 and _TOOL_MISS_ADJACENCY.get(scenario):
        # Hard negative: at least one adjacent tool present.
        neighbors = _TOOL_MISS_ADJACENCY[scenario]
        n_neighbors = max(1, min(len(neighbors), n_listed // 2))
        chosen_neighbors = rng.sample(neighbors, n_neighbors)
        remaining_pool = [
            t for t in all_tools
            if t != scenario and t not in chosen_neighbors
        ]
        n_rest = min(n_listed - n_neighbors, len(remaining_pool))
        rest = rng.sample(remaining_pool, n_rest)
        tools_listed = chosen_neighbors + rest
        rng.shuffle(tools_listed)
    else:
        # Easy negative: random tools excluding the scenario.
        pool = [t for t in all_tools if t != scenario]
        tools_listed = rng.sample(pool, min(n_listed, len(pool)))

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


def gen_non_tool(rng: random.Random) -> Sample:
    """
    v3+ collapsed class: any user query that should NOT trigger a tool
    response (greetings, casual chatter, opinions, general questions,
    everything between).

    Queries come from a DailyDialog-derived pool (see
    ``build_nontool_pool.py``) — real conversational distribution
    instead of 40 hand-curated strings.

    Targets are self-distilled from the base LFM2-Audio model on the
    same user audio with NO tools in the system prompt — preserving
    base behavior exactly. The fine-tune just learns to keep that
    behavior when tools appear in the system prompt.

    Tools are ALWAYS listed (v2 had 50% without). The negative signal
    we want is "tools in prompt does not force a tool response" — that
    signal is wasted when half the rows have no tools to ignore.
    """
    tools_listed = sample_tool_subset(rng, 1, 6)
    pool = _load_non_tool_pool()
    query = rng.choice(pool)
    return Sample(
        system_prompt=build_system_prompt(tools_listed, rng),
        user_query=query,
        target_text=DISTILL_SENTINEL,
        cls="non_tool",
        scenario="non_tool",
        tools_listed=tools_listed,
    )


def gen_tool_result_speak(rng: random.Random) -> Sample:
    """
    Turn-2 narration row: the coordinator already ran a tool and put a
    plain-text result into the system block via ``set_context()``.

    The model must read the ``Known facts`` block and answer naturally,
    NOT regenerate an ack (which would be a regression — the v1 LoRA
    over-fit on ack-and-stop and lost this capability).

    Tools listed always include the scenario whose result is being
    narrated — mirrors the real flow where turn 1's ack picked this tool
    and the dispatcher then produced its result.
    """
    tools_listed = sample_tool_subset(rng, 2, 8)
    scenario = rng.choice(tools_listed)
    query = fill_query(rng.choice(QUERIES[scenario]), rng)
    result_text, narration = synth_tool_result(scenario, query, rng)
    return Sample(
        system_prompt=build_system_prompt(
            tools_listed, rng, tool_result=result_text,
        ),
        user_query=query,
        target_text=narration,
        cls="tool_result_speak",
        scenario=scenario,
        tools_listed=tools_listed,
    )


def sample_one(rng: random.Random) -> Sample:
    """
    v4 mix doubles tool_miss share (14% → 28%) — v3 had tool_miss at
    80% acc due to undertraining: too few hard negatives, too few
    refusal templates. Together with the new hard-negative tools_listed
    construction in gen_tool_miss and the 19-template refusal pool,
    this targets the classifier-boundary failure mode where the model
    fuzzy-matches on query intent and ignores the tool list.

    tool_match (96.7% in v3) gives up 1 point of share to fund the
    tool_miss bump. tool_result_speak (100% in v3) drops 2 points.
    non_tool stays at 26% — the v3 60% accuracy on non_tool is mostly
    classifier-boundary (handled by the same tool_miss training) plus
    data-quality (handled by build_nontool_pool.py v4 filter changes).

    Target: 22/24/28/26 = tool_match / tool_result_speak / tool_miss / non_tool
    """
    r = rng.random()
    if r < 0.22:
        return gen_tool_match(rng)
    if r < 0.46:
        return gen_tool_result_speak(rng)
    if r < 0.74:
        return gen_tool_miss(rng)
    return gen_non_tool(rng)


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

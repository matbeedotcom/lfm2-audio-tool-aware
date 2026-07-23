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
        instruction = (
            "If a request needs one of these tools, acknowledge briefly and stop. "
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
    v2 mix balances ack and narration roughly evenly. v1 was 40/20/25/15
    (tool_match/tool_miss/general/chitchat) but lacked the turn-2
    narration class entirely, which caused the LoRA to ignore
    ``Known facts`` injected on turn 2. v2 adds it at ~30%, splitting
    the original tool budget so total tool-related rows stay similar.

    Target: 27/30/15/18/10 = tool_match / tool_result_speak / tool_miss
                              / general / chitchat
    """
    r = rng.random()
    if r < 0.27:
        return gen_tool_match(rng)
    if r < 0.57:
        return gen_tool_result_speak(rng)
    if r < 0.72:
        return gen_tool_miss(rng)
    if r < 0.90:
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

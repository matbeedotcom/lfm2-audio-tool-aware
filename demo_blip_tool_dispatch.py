"""
Demo: tool-aware v4.1 LFM2-Audio with blip-detected parallel tool dispatch.

A scripted multi-turn conversation that demonstrates the architectural
payoff of the v4.1 blip prefix: when the audio model decides to call
a tool, it emits a known codeword pattern as its first 2 audio frames,
and a coordinator can fire the tool dispatcher *in parallel* with the
spoken acknowledgement — eliminating the round-trip latency between
"ack ends" and "tool runs".

You will hear:
  - User query (pre-rendered TTS of the eval row).
  - notification.mp3 fires THE MOMENT the model commits to a tool call
    (during inference, before the assistant has finished generating).
  - The assistant's spoken acknowledgement (e.g. "let me check the
    weather for you.").
  - For tool_result_speak: a follow-up turn where the tool result is
    injected via the `Known facts you must use:` system-prompt block
    and the model narrates it ("it's 72 and sunny in tokyo.").

Usage:
    # Local fine-tuned checkpoint:
    python demo_blip_tool_dispatch.py \
        --finetuned-dir tools/lfm2_tool_aware/runs/v4_1/final \
        --eval-jsonl    tools/lfm2_tool_aware/eval_v4.distilled.jsonl \
        --notification  notification.mp3

    # Fine-tuned weights hosted on HuggingFace:
    python demo_blip_tool_dispatch.py \
        --finetuned-dir matbee/lfm2.5-audio-tool-aware-v4.1 \
        --eval-jsonl    tools/lfm2_tool_aware/eval_v4.distilled.jsonl \
        --notification  notification.mp3
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from smoke_inference import (  # type: ignore
    load_finetuned, load_wav, save_wav_int16, decode_audio_tokens,
    _normalize_audio_code_token,
)

# Optional web visualizer (orb_visualizer/) — enable with --visualize.
# Wrapped so the demo still runs cleanly in plain-terminal mode.
try:
    from orb_visualizer import (  # type: ignore
        start as _orb_start, emit as _orb_emit, blip as _orb_blip,
        audio_level as _orb_audio_level,
    )
    _ORB_AVAILABLE = True
except ImportError:
    _ORB_AVAILABLE = False
_VIZ_ENABLED = False

def _viz_emit(**kwargs) -> None:
    if _VIZ_ENABLED:
        _orb_emit(**kwargs)

def _viz_blip() -> None:
    if _VIZ_ENABLED:
        _orb_blip()

def _viz_audio_level(samples, source: str = "out") -> None:
    if _VIZ_ENABLED:
        _orb_audio_level(samples, source=source)


def _emit_user_envelope_async(wav: np.ndarray, sr: int, hz: int = 35):
    """Spawn a daemon thread that streams the RMS envelope of `wav`
    to the orb in real-time (matching ffplay's wallclock playback).

    Called BEFORE ``play_blocking(user_wav_path)`` — the thread runs
    in parallel and naturally finishes when the wav duration elapses.
    No-ops when the visualizer is disabled.
    """
    if not _VIZ_ENABLED or wav is None or wav.size == 0:
        return None
    import threading
    win = max(1, sr // hz)
    n_windows = wav.size // win

    def _run():
        t0 = time.monotonic()
        for i in range(n_windows):
            chunk = wav[i * win:(i + 1) * win]
            if chunk.size == 0:
                continue
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            _viz_audio_level(rms, source="in")
            # Sleep to align with real playback wallclock.
            target = t0 + (i + 1) / hz
            slack = target - time.monotonic()
            if slack > 0:
                time.sleep(slack)
        _viz_audio_level(0.0, source="in")  # explicit silence at end

    t = threading.Thread(target=_run, name="orb-user-envelope", daemon=True)
    t.start()
    return t

# ── Constants ────────────────────────────────────────────────────────

BLIP_CB0 = np.array([430, 127], dtype=np.int64)  # cb0 values at frames 0 + 1
# Mock tool results — what the dispatcher would have returned.
MOCK_TOOL_RESULTS = {
    "weather":   "Weather in Tokyo: 72°F, sunny.",
    "alarm":     "Alarm set for 7:00 AM tomorrow.",
    "calendar":  "Next event: 'Dentist' at 2:00 PM today.",
    "reminder":  "Reminder added: 'Call mom' at 6:00 PM.",
    "maps":      "Distance: 12 km, ETA 18 minutes via Route 1.",
    "search":    "Top result: Japan population is 125 million (2024).",
    "email":     "3 unread emails. Most recent: 'Project update' from Alice.",
    "music":     "Now playing: 'Take Five' by Dave Brubeck.",
    "news":      "Top headline: Markets rally on Fed rate hold.",
    "stock":     "AAPL: $182.45 (+1.2%) at market open.",
    "traffic":   "Light traffic on your route. ETA unchanged.",
    "transport": "Next train: 14 min. Lyft: 8 min, $14.",
    "translate": "'Bonjour' = 'Hello' (French → English).",
    "recipe":    "Banana bread: 350°F, 60 min. Need 3 ripe bananas.",
    "shopping":  "Added 'milk' to your shopping list.",
    "sports":    "Yankees won 5-2 against Red Sox.",
    "iot_lights": "Living room lights dimmed to 40%.",
    "iot_thermostat": "Thermostat set to 72°F.",
    "timer":     "Timer set for 10 minutes.",
}


def make_tool_result(scenario: str, user_query: str) -> str:
    """Generate a believable tool result that reflects the user's query.

    For scenarios where the result naturally depends on user-supplied
    parameters (alarm time, reminder text, weather city, ...) this beats
    the static MOCK_TOOL_RESULTS lookup, which can end up nonsensical
    (e.g. "set a reminder to take out the trash" → mock result "Reminder
    added: 'Call mom' at 6:00 PM"). Scenarios without sensible parameter
    extraction (news, stock, sports, ...) fall through to the static
    table."""
    q = user_query.strip()
    ql = q.lower()

    # Common "when" phrase — used by alarm/reminder/timer.
    when_re = re.search(
        r"\b(tomorrow(?:\s+(?:morning|afternoon|evening|night))?|"
        r"tonight|today|this\s+(?:morning|afternoon|evening|night)|"
        r"in\s+\d+\s+(?:minutes?|hours?|days?|seconds?)|"
        r"at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?|"
        r"\d{1,2}(?::\d{2})?\s*(?:am|pm)|"
        r"next\s+\w+)\b",
        ql,
    )
    when = when_re.group(1) if when_re else None
    # Trim awkward prefixes so "for at 6am" → "for 6am" and "for in 2 hours" reads cleanly.
    if when:
        when = re.sub(r"^(?:at\s+)", "", when)

    def _when_phrase(default: str = "later") -> str:
        """Compose a natural "for X" / "in X" phrase from the extracted
        when token so we don't say "for in 2 hours" or "for at 6am"."""
        w = when or default
        if w.startswith("in "):
            return w               # "in 2 hours" reads on its own
        return f"for {w}"          # "for tomorrow", "for 6:30 am"

    if scenario == "reminder":
        m = re.search(
            r"(?:remind(?:er)?\s+(?:me\s+)?(?:to\s+)?|set\s+a\s+reminder\s+(?:to\s+)?)"
            r"(.+?)(?:\s+(?:tomorrow|tonight|today|this\s+\w+|in\s+\d+\s+\w+|"
            r"at\s+\d+|next\s+\w+)|\s*\?|\s*$)",
            ql,
        )
        task = m.group(1).strip() if m else "your task"
        return f"Reminder added: '{task}' {_when_phrase()}."

    if scenario == "alarm":
        return f"Alarm set {_when_phrase('for the requested time')}."

    if scenario == "timer":
        m = re.search(r"(\d+)\s*(seconds?|minutes?|hours?|sec|min|hr)", ql)
        dur = f"{m.group(1)} {m.group(2)}" if m else (when or "10 minutes")
        return f"Timer set for {dur}."

    if scenario == "weather":
        city_m = re.search(
            r"(?:weather\s+(?:in|for|at)?|in|raining\s+in|hot\s+in|cold\s+in|"
            r"sunny\s+in|forecast\s+(?:for|in))\s+([a-z][a-z\s]{1,30}?)"
            r"(?:\s+(?:right\s+now|today|tomorrow|tonight))?\s*\??\s*$",
            ql,
        )
        if not city_m:
            city_m = re.search(r"\bin\s+([a-z][a-z\s]{1,20})\s*\??\s*$", ql)
        city = city_m.group(1).strip().title() if city_m else "your area"
        # Deterministic per-city so repeats give the same forecast
        h = sum(ord(c) for c in city) % 30
        temp = 60 + h            # 60-89°F
        conds = ["sunny", "partly cloudy", "overcast", "clear", "light rain", "breezy"]
        cond = conds[h % len(conds)]
        return f"Weather in {city}: {temp}°F, {cond}."

    if scenario == "shopping":
        m = re.search(
            r"(?:add|put)\s+(.+?)\s+(?:to|on)\s+(?:my\s+|the\s+)?(?:shopping\s+)?list",
            ql,
        ) or re.search(r"(?:i\s+need|buy|get)\s+(.+?)(?:\s+from\s+|\s*\?|\s*$)", ql)
        item = m.group(1).strip() if m else "milk"
        return f"Added '{item}' to your shopping list."

    if scenario == "maps":
        m = re.search(
            r"(?:to|directions?\s+to|navigate\s+to|get\s+to|nearest)\s+"
            r"(.+?)(?:\s+from\s+|\s*\?|\s*$)",
            ql,
        )
        dest = m.group(1).strip() if m else "your destination"
        return f"Distance to {dest}: 12 km, ETA 18 minutes via Route 1."

    if scenario == "music":
        m = re.search(
            r"(?:play|put\s+on|queue)\s+(?:some\s+)?(.+?)(?:\s+by\s+|\s*\?|\s*$)",
            ql,
        )
        what = m.group(1).strip() if m else "jazz"
        return f"Now playing: {what}."

    if scenario == "search":
        m = re.search(
            r"(?:look\s+up|search\s+(?:for\s+)?|find\s+(?:me\s+)?|google|"
            r"what(?:\s+is|'?s)|how\s+(?:much|many|tall|big))\s+(.+?)"
            r"(?:\s*\?|\s*$)",
            ql,
        )
        q_text = m.group(1).strip() if m else q
        return f"Top result for '{q_text}'."

    if scenario == "translate":
        m = re.search(
            r"(?:translate|how\s+do\s+you\s+say)\s+['\"]?(.+?)['\"]?"
            r"(?:\s+(?:to|into|in)\s+([a-z]+))?\s*\??\s*$",
            ql,
        )
        phrase = m.group(1).strip() if m else "hello"
        lang = (m.group(2) if m and m.lastindex and m.lastindex >= 2
                and m.group(2) else "french")
        return f"'{phrase}' → ({lang}) translation returned."

    if scenario == "transport":
        m = re.search(
            r"(?:lyft|uber|taxi|train|bus)\s+(?:to|cost\s+to|fare\s+to)?\s*(.+?)"
            r"\s*\??\s*$",
            ql,
        )
        dest = m.group(1).strip() if m else "your destination"
        return f"Lyft to {dest}: 8 min away, $14."

    if scenario == "iot_lights":
        m_room = re.search(
            r"\b(living\s+room|kitchen|bedroom|bathroom|hallway|office)\b", ql)
        room = m_room.group(1) if m_room else "living room"
        if "off" in ql:
            return f"{room.title()} lights turned off."
        if "dim" in ql:
            return f"{room.title()} lights dimmed to 40%."
        if "on" in ql:
            return f"{room.title()} lights turned on."
        return f"{room.title()} lights adjusted."

    if scenario == "iot_thermostat":
        m = re.search(r"(\d{2,3})\s*°?\s*[fc]?\b", ql)
        t = m.group(1) if m else "72"
        return f"Thermostat set to {t}°F."

    if scenario == "recipe":
        m = re.search(
            r"(?:recipe\s+for|how\s+(?:do\s+i\s+)?(?:make|bake|cook))\s+(.+?)"
            r"(?:\s*\?|\s*$)",
            ql,
        )
        dish = m.group(1).strip() if m else "the dish"
        return f"{dish.title()}: ingredients and steps queued."

    # Fall back to static mock for scenarios without sensible parameter
    # extraction (news, stock, sports, traffic, email, calendar, ...).
    return MOCK_TOOL_RESULTS.get(scenario, "Done.")

# Single-glyph icons rendered at the centre of the orb when a tool is
# dispatched. Kept ASCII-friendly so they decode on any system.
TOOL_ICONS: dict[str, str] = {
    "weather":   "☀",
    "alarm":     "⏰",
    "calendar":  "▣",
    "reminder":  "✎",
    "maps":      "✧",
    "search":    "⌕",
    "email":     "✉",
    "music":     "♪",
    "news":      "▤",
    "stock":     "$",
    "traffic":   "▲",
    "transport": "⇄",
    "translate": "⌬",
    "recipe":    "◴",
    "shopping":  "▥",
    "sports":    "◉",
    "iot_lights":     "◔",
    "iot_thermostat": "◐",
    "timer":     "⧗",
}

# Colorize terminal output (no extra dep)
RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
BLUE    = "\033[34m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
RED     = "\033[31m"
CYAN    = "\033[36m"
MAGENTA = "\033[35m"


def banner(text: str, color: str = CYAN) -> None:
    bar = "─" * (len(text) + 4)
    print(f"\n{color}{bar}{RESET}")
    print(f"{color}│ {BOLD}{text}{RESET}{color} │{RESET}")
    print(f"{color}{bar}{RESET}")


def play_blocking(path: Path) -> None:
    """Play a WAV or MP3 through the default sound device, block until done."""
    subprocess.run(
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)],
        check=False,
    )


def play_async(path: Path) -> subprocess.Popen:
    """Fire-and-forget playback — returns the Popen handle."""
    return subprocess.Popen(
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)],
    )


def open_pcm_sink(sample_rate: int = 24000) -> subprocess.Popen:
    """Open ffplay reading mono int16 PCM from stdin. Write bytes to
    ``proc.stdin`` as audio frames are decoded; close stdin and call
    ``proc.wait()`` when done. Use larger buffer + low-latency settings
    so frames play immediately as they're written."""
    return subprocess.Popen(
        ["ffplay",
         "-f", "s16le", "-ar", str(sample_rate), "-ac", "1",
         "-nodisp", "-autoexit", "-loglevel", "quiet",
         "-fflags", "+nobuffer", "-flags", "low_delay",
         "-probesize", "32", "-analyzeduration", "0",
         "-i", "pipe:0"],
        stdin=subprocess.PIPE,
        bufsize=0,
    )


def decode_audio_chunk(tokens: list[torch.Tensor], processor) -> np.ndarray:
    """Streaming variant of decode_audio_tokens that decodes EXACTLY the
    passed tokens (no EOA-drop) — caller is responsible for excluding
    the EOA sentinel. Mimi.decode is stateful so chunk boundaries may
    have small artifacts, acceptable for demo playback."""
    if not tokens:
        return np.zeros(0, dtype=np.float32)
    norms = [_normalize_audio_code_token(t) for t in tokens]
    stacked = torch.stack(norms, dim=1).unsqueeze(0)  # [1, 8, T]
    cpu = stacked.detach().cpu()
    lo, hi = int(cpu.min().item()), int(cpu.max().item())
    if lo < 0 or hi >= 2048:
        return np.zeros(0, dtype=np.float32)
    mimi = processor.mimi
    try:
        mimi_device = next(mimi.parameters()).device
        stacked = stacked.to(mimi_device)
    except StopIteration:
        pass
    with torch.no_grad():
        waveform = mimi.decode(stacked)[0]
    arr = waveform.detach().float().cpu().numpy()
    if arr.ndim == 2:
        arr = arr[0]
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def write_pcm_to_sink(samples: np.ndarray, sink: subprocess.Popen) -> None:
    """Convert float32 [-1, 1] → int16 LE, write to the ffplay pipe.
    Silently no-ops if the sink died (user Ctrl-C'd playback, etc.)."""
    if sink.stdin is None or sink.stdin.closed:
        return
    int16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    try:
        sink.stdin.write(int16.tobytes())
        sink.stdin.flush()
    except (BrokenPipeError, OSError):
        pass


def pick_demo_rows(eval_jsonl: Path,
                   n_tool_match: int = 3,
                   n_non_tool: int = 3,
                   tool_match_pool_size: int = 18) -> dict[str, list[dict]]:
    """Group eval rows by class. tool_match returns a *pool* (size set
    by ``tool_match_pool_size``) so the main loop can retry until
    ``n_tool_match`` rows successfully emit the blip (~90% TPR per the
    validator → need ~3-4 candidates per successful blip).

    Scenarios are diversified: tool_match picks at most one row per
    scenario (in priority order) before re-sampling within scenario,
    so the 3 tool_match turns naturally span weather/alarm/calendar/
    etc. rather than all being weather."""
    rows = [json.loads(l) for l in eval_jsonl.read_text().splitlines() if l.strip()]
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if (eval_jsonl.parent / r["user_audio_path"]).exists():
            by_class[r["class"]].append(r)

    picked: dict[str, list[dict]] = {}

    # tool_match: diversify by scenario — first row per scenario in
    # priority order, then a second row per scenario, etc.
    tool_match_pool = by_class.get("tool_match", [])
    prio = ["weather", "alarm", "calendar", "reminder", "iot_thermostat",
            "search", "maps", "music", "iot_lights", "recipe", "stock",
            "news", "sports", "translate", "transport", "email"]
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    for r in tool_match_pool:
        by_scenario[r.get("scenario", "_other")].append(r)
    ordered: list[dict] = []
    # Round-robin: take 1 row per scenario per round
    for round_i in range(20):  # high upper bound
        added = False
        for s in prio:
            if round_i < len(by_scenario.get(s, [])):
                ordered.append(by_scenario[s][round_i])
                added = True
        # Catch any scenarios not in prio
        for s, rs in by_scenario.items():
            if s not in prio and round_i < len(rs):
                ordered.append(rs[round_i])
                added = True
        if not added:
            break
    picked["tool_match"]      = ordered[:tool_match_pool_size]
    picked["tool_match_count"] = [n_tool_match]  # carried as list to fit dict[str, list]

    # non_tool: take the first N (no scenario diversification — they're all chitchat)
    picked["non_tool"] = (by_class.get("non_tool", []) or [])[:n_non_tool]

    return picked


def stream_turn(
    model, processor, system_prompt: str, user_wav: np.ndarray, sample_rate: int,
    *, on_blip: callable, max_new_tokens: int = 200,
    pcm_sink: subprocess.Popen | None = None, chunk_frames: int = 4,
    print_text: bool = True,
) -> tuple[str, list[torch.Tensor], float | None, list[int],
           float | None, float]:
    """Run one turn, watching for the blip codeword pattern in the first 2
    audio frames. Calls `on_blip(elapsed_seconds)` if/when detected.

    If ``pcm_sink`` is given, decodes audio in chunks of ``chunk_frames``
    (default 4 = 320ms) and streams int16 PCM to its stdin so the user
    hears the assistant speak as it generates instead of after.

    Returns (decoded_text, audio_tokens, time_to_blip_or_None,
    first_4_cb0_codes_for_diagnostics, time_to_first_audio_or_None,
    monotonic_at_first_audio_or_at_return).
    """
    from liquid_audio import ChatState  # lazy import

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
    audio_tokens: list[torch.Tensor] = []
    # pending tokens awaiting a decode chunk. We always keep at least 1
    # back so the final EOA marker (per-codebook value 2048) can be
    # detected + skipped (otherwise Mimi crashes on out-of-range codes).
    pending: list[torch.Tensor] = []
    audio_cb0: list[int] = []
    blip_seen = False
    blip_time: float | None = None
    first_audio_relative: float | None = None
    first_audio_monotonic: float | None = None
    t0 = time.monotonic()

    for token in model.generate_interleaved(
        **chat,
        max_new_tokens=max_new_tokens,
        audio_temperature=1.0,
        audio_top_k=4,
    ):
        if token.numel() == 1:
            piece = processor.text.decode(token)
            if piece:
                visible = piece.replace("<|text_end|>", "")
                text_pieces.append(visible)
                if visible and print_text:
                    print(visible, end="", flush=True)
        else:
            audio_tokens.append(token)
            pending.append(token)
            if first_audio_monotonic is None:
                first_audio_monotonic = time.monotonic()
                first_audio_relative  = first_audio_monotonic - t0
            arr = token.detach().cpu().numpy().squeeze().reshape(-1)
            audio_cb0.append(int(arr[0]))
            if not blip_seen and len(audio_cb0) >= 2:
                if audio_cb0[0] == BLIP_CB0[0] and audio_cb0[1] == BLIP_CB0[1]:
                    blip_seen = True
                    blip_time = time.monotonic() - t0
                    on_blip(blip_time)

            # Stream-decode every chunk_frames new frames. Keep the last
            # token pending so we can detect EOA at finish time.
            if pcm_sink is not None and len(pending) > chunk_frames:
                ready = pending[:-1]
                pending = pending[-1:]
                pcm = decode_audio_chunk(ready, processor)
                if pcm.size:
                    write_pcm_to_sink(pcm, pcm_sink)
                    # Drive the orb's waveform off real assistant audio.
                    # Server-side throttle drops if calls exceed ~35 Hz.
                    _viz_audio_level(pcm, source="out")

    # Flush remaining tokens. Drop the last token if it's the EOA
    # sentinel (all codebooks = 2048).
    if pending:
        tail_cb = pending[-1].detach().cpu().numpy().squeeze().reshape(-1)
        if tail_cb.size and int(tail_cb[0]) >= 2048:
            tail = pending[:-1]
        else:
            tail = pending
        if pcm_sink is not None and tail:
            pcm = decode_audio_chunk(tail, processor)
            if pcm.size:
                write_pcm_to_sink(pcm, pcm_sink)
                _viz_audio_level(pcm, source="out")
    # Explicit silence after the assistant finishes — the wave settles.
    _viz_audio_level(0.0, source="out")

    return ("".join(text_pieces).strip(), audio_tokens, blip_time,
            audio_cb0[:4], first_audio_relative,
            first_audio_monotonic if first_audio_monotonic is not None
            else time.monotonic())


def render_assistant_wav(audio_tokens: list[torch.Tensor], processor,
                         out_path: Path, sample_rate: int = 24000) -> None:
    if not audio_tokens:
        return
    samples = decode_audio_tokens(audio_tokens, processor)
    if samples is None or samples.size == 0:
        return
    save_wav_int16(out_path, samples, sample_rate)


def format_tools(tools: list[str]) -> str:
    bullet = "\n".join(f"- {t}: ({t} tool)" for t in tools)
    return (
        "Respond with interleaved text and audio.\n\n"
        f"Tools available:\n{bullet}\n\n"
        "If a request needs one of these listed tools, acknowledge "
        "briefly and stop. If a request needs a tool that is NOT in "
        "this list, politely decline — do not pretend a tool exists. "
        "If known facts are provided below, use them to answer the "
        "user directly without acknowledging again. Otherwise answer "
        "normally."
    )


def format_tools_with_context(tools: list[str], context_text: str) -> str:
    return format_tools(tools) + f"\n\nKnown facts you must use when relevant:\n{context_text}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finetuned-dir", type=Path, required=True)
    ap.add_argument("--eval-jsonl",    type=Path, required=True)
    ap.add_argument("--notification",  type=Path, required=True,
                    help="MP3/WAV played the moment the blip fires.")
    ap.add_argument("--base-model",    default="LiquidAI/LFM2.5-Audio-1.5B")
    ap.add_argument("--device",        default="cuda")
    ap.add_argument("--out-dir",       type=Path,
                    default=Path("tools/lfm2_tool_aware/demo_outputs"))
    ap.add_argument("--no-play",       action="store_true",
                    help="skip playback (CI/headless); still saves WAVs.")
    ap.add_argument("--buffered-playback", action="store_true",
                    help="play full ack after generation finishes "
                         "(legacy mode). Default is streaming PCM "
                         "decoded every 4 frames (320ms chunks).")
    ap.add_argument("--chunk-frames",  type=int, default=4,
                    help="Mimi frames per decode chunk (streaming mode). "
                         "Smaller = lower latency, more decode overhead.")
    ap.add_argument("--n-tool-match",  type=int, default=3,
                    help="Number of successful tool_match turns to demo. "
                         "Each shows the blip-detected parallel dispatch.")
    ap.add_argument("--n-non-tool",    type=int, default=3,
                    help="Number of non_tool chitchat turns to demo. "
                         "Each shows the model correctly NOT emitting a blip.")
    ap.add_argument("--visualize",     action="store_true",
                    help="Serve the orb web UI (see orb_visualizer/). "
                         "Open the printed URL in a browser to watch state "
                         "transitions and the tool-dispatch blip in sync "
                         "with the audio.")
    ap.add_argument("--viz-port",      type=int, default=7777,
                    help="Port for the orb visualizer HTTP/SSE server.")
    ap.add_argument("--no-warmup",     action="store_true",
                    help="Skip the silent warmup pass that pays the "
                         "first-inference cost (CUDA compile, Mimi JIT, "
                         "KV-cache alloc). Without warmup, turn 1's "
                         "timing is misleading.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.visualize:
        if not _ORB_AVAILABLE:
            print(f"{RED}--visualize requested but orb_visualizer module "
                  f"not importable. Check tools/lfm2_tool_aware/orb_visualizer/.{RESET}")
        else:
            global _VIZ_ENABLED
            _VIZ_ENABLED = True
            url = _orb_start(port=args.viz_port)
            print(f"{MAGENTA}{BOLD}orb visualizer:{RESET}{MAGENTA} {url}  "
                  f"(open in your browser){RESET}")
            # Start a new conversation in the waiting state — the orb's
            # at-rest visual is a calm cyan pulse, no greeting text.
            # Explicit clears for every sticky field guarantee a clean
            # slate even when this is the second+ demo run against a
            # long-lived server instance.
            _viz_emit(state="waiting", primary="", subtext="", icon="",
                      secondary="waiting",
                      log=("system", "demo starting…"))

    print(f"{DIM}loading v4.1 finetune from {args.finetuned_dir} …{RESET}")
    model, processor = load_finetuned(args.base_model, args.finetuned_dir, args.device)

    by_class = pick_demo_rows(args.eval_jsonl,
                              n_tool_match=args.n_tool_match,
                              n_non_tool=args.n_non_tool)
    if not by_class.get("tool_match") and not by_class.get("non_tool"):
        print(f"{RED}no demo rows could be selected — check eval_jsonl path{RESET}")
        return

    banner("v4.1 BLIP-DETECTED PARALLEL TOOL DISPATCH DEMO", MAGENTA)
    print(f"  finetune     : {args.finetuned_dir}")
    print(f"  notification : {args.notification}")
    print(f"  out-dir      : {args.out_dir}")
    print(f"  blip cb0     : {BLIP_CB0.tolist()}  (frames 0 + 1 → blip detected)")
    print(f"  plan         : {args.n_tool_match}× tool_match  +  {args.n_non_tool}× non_tool "
          f"(no tool_miss)")
    print(f"  tool_match pool: {len(by_class.get('tool_match', []))} candidates "
          f"available (retries on blip-miss until {args.n_tool_match} succeed)")

    # Build linear demo plan: walk tool_match pool first (retry on blip-miss),
    # capping at args.n_tool_match successes; then non_tool turns.
    tool_match_pool = by_class.get("tool_match", [])
    non_tool_rows   = by_class.get("non_tool", [])

    # ── Warmup pass ─────────────────────────────────────────────────
    # The first inference call pays a hidden one-time cost: CUDA
    # kernel compile, KV-cache alloc, Mimi-decoder JIT, etc. — easily
    # 1-2s extra on top of normal latency. Run a silent throwaway turn
    # so the FIRST recorded tool_match shows realistic timing.
    if not args.no_warmup:
        warm_row = (tool_match_pool[:1] or non_tool_rows[:1] or [None])[0]
        if warm_row is not None:
            warm_path = args.eval_jsonl.parent / warm_row["user_audio_path"]
            if warm_path.exists():
                print(f"{DIM}warming up (silent throwaway inference) …{RESET}",
                      end="", flush=True)
                t_warm0 = time.monotonic()
                warm_user_wav, warm_sr = load_wav(warm_path)
                stream_turn(
                    model, processor,
                    system_prompt=format_tools(warm_row.get("tools_listed", [])),
                    user_wav=warm_user_wav, sample_rate=warm_sr,
                    on_blip=lambda _: None,
                    pcm_sink=None,            # silent — no playback
                    chunk_frames=args.chunk_frames,
                    max_new_tokens=40,        # just enough to populate caches
                    print_text=False,         # don't leak text into the banner
                )
                print(f" done in {(time.monotonic() - t_warm0)*1000:.0f}ms")

    turn_idx = 0
    tool_match_succ = 0
    # Track per-turn metrics for the final summary
    summary: list[dict] = []
    # ── Stage 1: tool_match (until n succeed)
    tool_match_attempt = 0
    for row in tool_match_pool:
        if tool_match_succ >= args.n_tool_match:
            break
        tool_match_attempt += 1
        cls = row["class"]
        scenario = row.get("scenario", "?")
        user_query = row["user_query"]
        tools_listed = row.get("tools_listed", [])
        color = GREEN
        retry_tag = f"  (attempt {tool_match_attempt} → seeking blip "
        retry_tag += f"{tool_match_succ + 1}/{args.n_tool_match})"
        banner(f"TURN {turn_idx + 1}: tool_match  (scenario={scenario}){retry_tag}", color)
        ok = _play_turn(
            row, cls, scenario, user_query, tools_listed, color, args,
            model, processor, turn_idx + 1, summary,
        )
        if ok:
            turn_idx += 1
            tool_match_succ += 1

    if tool_match_succ < args.n_tool_match:
        print(f"{YELLOW}  warning: only {tool_match_succ}/{args.n_tool_match} "
              f"tool_match blips produced after exhausting "
              f"{len(tool_match_pool)} candidates{RESET}")

    # ── Stage 2: non_tool chitchat turns (all play, no retry — they're
    #            never expected to blip)
    for row in non_tool_rows[:args.n_non_tool]:
        cls = row["class"]
        scenario = row.get("scenario", "?")
        user_query = row["user_query"]
        tools_listed = row.get("tools_listed", [])
        color = BLUE
        banner(f"TURN {turn_idx + 1}: non_tool  (scenario={scenario})", color)
        _play_turn(
            row, cls, scenario, user_query, tools_listed, color, args,
            model, processor, turn_idx + 1, summary,
        )
        turn_idx += 1

    banner("DEMO COMPLETE", MAGENTA)
    print(f"  rendered audio in {args.out_dir}/")
    if summary:
        print(f"\n  {BOLD}per-turn summary{RESET}")
        for s in summary:
            blip_str = (f"{MAGENTA}🔔 T+{s['blip_ms']:.0f}ms{RESET}"
                        if s["blip_ms"] is not None
                        else f"{DIM}—{RESET}")
            print(f"    turn {s['turn']:>2}  {s['cls']:<15} "
                  f"gen={s['gen_ms']:>5.0f}ms  blip={blip_str:<25}  "
                  f"cb0={s['cb0_head']}")

    if _VIZ_ENABLED:
        _viz_emit(state="waiting",
                  primary="",
                  subtext="",
                  icon="",
                  secondary="demo complete",
                  log=("system", f"demo done — {len(summary)} turns"))
        print(f"\n  {MAGENTA}orb visualizer still serving at "
              f"http://127.0.0.1:{args.viz_port}/  "
              f"(Ctrl-C to exit){RESET}")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    return

# Inline-helper used by main(); defined as a nested-ish helper at module
# scope so it can capture the model/processor without passing them
# everywhere. It returns True iff the turn "succeeded" (i.e. for
# tool_match: the blip fired; for non_tool: always True).
def _play_turn(row: dict, cls: str, scenario: str, user_query: str,
               tools_listed: list[str], color: str, args, model, processor,
               turn_num: int, summary: list[dict]) -> bool:
    """Play one demo turn (user audio → streaming model output → optional
    narration follow-up). Records metrics into ``summary``.

    Returns True if the turn "succeeded":
      - tool_match: True iff the blip codeword fired.
      - non_tool:   always True (no blip is the correct behavior).
    """
    print(f"  {DIM}tools_listed:{RESET} {', '.join(tools_listed) or '(none)'}")
    print(f"  {BOLD}USER:{RESET} {user_query!r}")

    user_wav_path = args.eval_jsonl.parent / row["user_audio_path"]
    # ── State 2: listening (user audio plays through to speakers,
    #            envelope thread drives the waveform from `in` source) ──
    _viz_emit(state="listening",
              primary="",
              subtext="",
              icon="",
              secondary="listening",
              log=("user", user_query))
    # Load the wav up-front so the envelope thread sees the same samples
    # ffplay will play. Started just before play_blocking so the audio
    # the user hears matches the wave they see on the orb.
    user_wav, sr = load_wav(user_wav_path)
    if not args.no_play:
        print(f"  {DIM}▶ playing user audio …{RESET}")
        _emit_user_envelope_async(user_wav, sr)
        play_blocking(user_wav_path)

    # Mirror of user audio at 24kHz for the combined-WAV prepend. Most
    # eval rows are already 24kHz (Kokoro); resample only when needed.
    if sr == 24000:
        user_wav_24k = user_wav.astype(np.float32)
    else:
        try:
            from scipy.signal import resample_poly  # type: ignore
            user_wav_24k = resample_poly(user_wav, 24000, sr).astype(np.float32)
        except ImportError:
            print(f"  {YELLOW}  scipy missing — user audio not "
                  f"prepended (sr={sr} ≠ 24kHz){RESET}")
            user_wav_24k = np.zeros(0, dtype=np.float32)
    # Anchor for inference-latency timing: the moment the user audio
    # would have stopped reaching the model. With --no-play we never
    # actually played it, but the model still consumes it as a fixed-
    # length input, so use "now" as the start-of-inference moment.
    t_user_audio_end = time.monotonic()

    # ── State 3: responding (model thinking + speaking its reply) ──
    # Stays in this state for non-tool turns through the whole spoken
    # reply. For tool turns it flips to `tool_ack` the moment the blip
    # codeword is detected (~200ms into the audio).
    _viz_emit(state="responding", primary="", subtext="", icon="",
              secondary="responding")

    # Pre-compute the tool result the moment we know the scenario so
    # it's ready for the `tool_result` transition after the ack ends.
    precomputed_tool_result: str | None = (
        make_tool_result(scenario, user_query)
        if scenario in MOCK_TOOL_RESULTS else None
    )

    notif_handle = {"started_at": None, "popen": None}

    def on_blip(elapsed: float):
        print(f"\n  {MAGENTA}{BOLD}🔔 BLIP DETECTED @ T+{elapsed*1000:.0f}ms"
              f" → DISPATCHING TOOL{RESET}")
        if not args.no_play:
            notif_handle["popen"] = play_async(args.notification)
            notif_handle["started_at"] = time.monotonic()
        _viz_blip()
        # ── State 4: tool_ack (amber, tool name as primary) ──
        # Shown while the assistant speaks "let me check the weather…".
        # Result text is NOT shown yet — the tool hasn't returned in
        # the user's mental model. Subtext gets filled with the ack
        # text once stream_turn finishes.
        _viz_emit(state="tool_ack",
                  primary=scenario,
                  subtext="",
                  icon=TOOL_ICONS.get(scenario, "⚙"),
                  secondary=f"calling {scenario}")

    streaming_audio = (not args.no_play) and (not args.buffered_playback)
    sink: subprocess.Popen | None = None
    if streaming_audio:
        sink = open_pcm_sink(sample_rate=24000)

    print(f"  {BOLD}ASSISTANT (streaming text):{RESET} ", end="")
    t_gen_start = time.monotonic()
    (text, audio_tokens, blip_time, cb0_head,
     _ack_first_audio_rel, _ack_first_audio_mono) = stream_turn(
        model, processor,
        system_prompt=format_tools(tools_listed),
        user_wav=user_wav, sample_rate=sr,
        on_blip=on_blip,
        pcm_sink=sink, chunk_frames=args.chunk_frames,
    )
    t_ack_gen_end = time.monotonic()
    gen_elapsed = t_ack_gen_end - t_gen_start
    print()  # newline after streaming text

    if sink is not None:
        try:
            sink.stdin.close()
        except Exception:
            pass
        sink.wait()
    t_ack_audio_end = time.monotonic()  # speakers have actually gone silent

    text_clean = re.sub(r"<\|[^|]*\|>", "", text).strip()
    print(f"  {DIM}generated text: {text_clean!r} ({gen_elapsed*1000:.0f}ms total){RESET}")
    cb0_str = ", ".join(str(c) for c in cb0_head) if cb0_head else "(no audio)"
    match_first = (
        "✓ blip" if blip_time is not None
        else f"✗ no blip (expected [{BLIP_CB0[0]}, {BLIP_CB0[1]}])"
    )
    print(f"  {DIM}first-4 cb0 codes: [{cb0_str}]  → {match_first}{RESET}")

    # Tool dispatch result + parallel-dispatch metric. The result was
    # already pre-computed before stream_turn and emitted to the orb
    # from inside on_blip — we just surface it here for logging.
    tool_result: str | None = (
        precomputed_tool_result if blip_time is not None else None
    )
    if tool_result is not None:
        tool_dispatch_delta = (gen_elapsed - blip_time) * 1000
        print(f"  {GREEN}  tool result returned: {tool_result!r}{RESET}")
        print(f"  {GREEN}  PARALLEL-DISPATCH WIN: blip-to-end gap = "
              f"{tool_dispatch_delta:.0f}ms{RESET}")
        print(f"  {DIM}  (a coordinator using ack-end detection would have "
              f"waited this long before starting the tool){RESET}")

    # tool_match candidates that miss the blip are not counted — caller
    # will skip recording + retry. Notification cleanup short-circuits.
    if cls == "tool_match" and blip_time is None:
        print(f"  {YELLOW}  tool_match blip missed on this row — "
              f"trying next candidate …{RESET}")
        _viz_emit(state="error",
                  primary="—",
                  subtext="",
                  icon="",
                  secondary="no blip — retrying",
                  log=("system", f"missed blip on {scenario}; retrying"))
        if notif_handle.get("popen") is not None:
            notif_handle["popen"].wait()
        return False

    # Surface the spoken text as subtext. The state is unchanged here:
    #   - tool turns are still in `tool_ack` (set by on_blip) — subtext
    #     becomes the assistant's ack, e.g. "let me check the weather"
    #   - non-tool turns are still in `responding` — subtext becomes
    #     the full spoken reply
    _viz_emit(subtext=text_clean or "",
              log=("assistant", text_clean or "(no text)"))

    # Decode the ack samples now; if there's a narration follow-up we'll
    # concat with a silence gap (matching the real-world wallclock idle)
    # before writing the combined WAV.
    ack_samples = decode_audio_tokens(audio_tokens, processor)
    if ack_samples.size and not args.no_play and args.buffered_playback:
        tmp_ack = args.out_dir / f"_turn{turn_num:02d}_{cls}_ack_buffered.wav"
        save_wav_int16(tmp_ack, ack_samples, 24000)
        print(f"  {DIM}▶ playing assistant ack (buffered) …{RESET}")
        play_blocking(tmp_ack)
        tmp_ack.unlink(missing_ok=True)

    # Record metrics
    summary.append({
        "turn":     turn_num,
        "cls":      cls,
        "scenario": scenario,
        "gen_ms":   gen_elapsed * 1000.0,
        "blip_ms":  blip_time * 1000.0 if blip_time is not None else None,
        "cb0_head": cb0_head,
    })

    # Follow-up narration turn (only when a tool was actually dispatched)
    narration_samples = np.zeros(0, dtype=np.float32)
    gap_samples_count = 0
    if tool_result is not None:
        print(f"\n  {BOLD}{CYAN}↻ TURN {turn_num}b (tool_result_speak):{RESET}")
        print(f"  {DIM}injecting via Known-facts block: {tool_result!r}{RESET}")
        # ── State 5: tool_result (green, result text + ✓ as primary) ──
        # The tool has now "returned" — flip from the amber tool_ack
        # view to the green tool_result view. Narration subtext will
        # be filled in once stream_turn returns the spoken text.
        _viz_emit(state="tool_result",
                  primary=tool_result,
                  subtext="",
                  icon="✓",
                  secondary=f"{scenario} returned")
        sink2: subprocess.Popen | None = None
        if streaming_audio:
            sink2 = open_pcm_sink(sample_rate=24000)
        print(f"  {BOLD}ASSISTANT (streaming text):{RESET} ", end="")
        t_narr_call = time.monotonic()
        (text2, audio_tokens2, _, _,
         narr_first_audio_rel, narr_first_audio_mono) = stream_turn(
            model, processor,
            system_prompt=format_tools_with_context(tools_listed, tool_result),
            user_wav=user_wav, sample_rate=sr,
            on_blip=lambda _: None,
            pcm_sink=sink2, chunk_frames=args.chunk_frames,
        )
        text2_clean = re.sub(r"<\|[^|]*\|>", "", text2).strip()
        # Surface the narration as subtext BEFORE sink2.wait() so it
        # appears while the buffered audio is still draining through
        # ffplay — otherwise the text only shows up after speech ends.
        _viz_emit(subtext=text2_clean or "",
                  log=("assistant", text2_clean or "(no text)"))
        if sink2 is not None:
            try:
                sink2.stdin.close()
            except Exception:
                pass
            sink2.wait()
        print()
        print(f"  {DIM}generated text: {text2_clean!r}{RESET}")

        # Real-world idle gap = wallclock between speakers-go-silent
        # after the ack and first narration sample being produced.
        gap_sec = max(0.0, narr_first_audio_mono - t_ack_audio_end)
        gap_samples_count = int(gap_sec * 24000)
        print(f"  {DIM}idle gap (ack end → narration first audio): "
              f"{gap_sec*1000:.0f}ms{RESET}")
        narration_samples = decode_audio_tokens(audio_tokens2, processor)

    # Inference-latency gap = wallclock between end-of-user-audio and
    # first ack audio sample produced by the model. Reflects the real
    # "user stops talking → assistant starts talking" delay.
    inference_gap_sec = max(0.0, _ack_first_audio_mono - t_user_audio_end)
    inference_gap_samples = int(inference_gap_sec * 24000)
    if user_wav_24k.size or inference_gap_samples > 0:
        print(f"  {DIM}inference gap (user audio end → first ack audio): "
              f"{inference_gap_sec*1000:.0f}ms{RESET}")

    # Write the combined WAV: user + (inference latency) + ack +
    # (idle gap) + narration. Each piece is silent-gap padded with the
    # actual wallclock delay so the playback feels like a real session.
    pieces = []
    if user_wav_24k.size:
        pieces.append(user_wav_24k)
    if inference_gap_samples > 0:
        pieces.append(np.zeros(inference_gap_samples, dtype=np.float32))
    if ack_samples.size:
        pieces.append(ack_samples)
    if gap_samples_count > 0:
        pieces.append(np.zeros(gap_samples_count, dtype=np.float32))
    if narration_samples.size:
        pieces.append(narration_samples)
    if pieces:
        combined = np.concatenate(pieces)
        combined_wav = args.out_dir / f"turn{turn_num:02d}_{cls}.wav"
        save_wav_int16(combined_wav, combined, 24000)
        secs = len(combined) / 24000.0
        print(f"  {DIM}saved combined WAV: {combined_wav.name} "
              f"({secs:.1f}s = "
              f"{user_wav_24k.size/24000:.1f}s user + "
              f"{inference_gap_samples/24000:.1f}s inference + "
              f"{ack_samples.size/24000:.1f}s ack + "
              f"{gap_samples_count/24000:.1f}s idle + "
              f"{narration_samples.size/24000:.1f}s narration){RESET}")

    # Let any lingering notification playback finish
    if notif_handle.get("popen") is not None:
        notif_handle["popen"].wait()

    # Between turns the orb returns to the waiting state. Distinct from
    # `listening` (which implies active mic capture) — `waiting` is the
    # calm at-rest visual. Clear icon too so the previous turn's
    # ✓/tool-glyph doesn't bleed into snapshots served to late-joining
    # browser tabs.
    _viz_emit(state="waiting", primary="", subtext="", icon="",
              secondary="waiting")
    return True


if __name__ == "__main__":
    main()

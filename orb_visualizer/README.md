# orb_visualizer

A web-based "sentient core" orb that visualises the v4.1 blip
tool-dispatch demo as it runs — listening pulse, thinking spin,
tool-call burst, and a streaming transcript panel.

```
┌──────────────────────────────────────────┬───────────────────────┐
│                                          │  transcript    live   │
│                                          │                       │
│           ╭────────────╮                 │  user                 │
│         ✧│              │✧                │    what's the weather │
│          │     Hi       │                 │                       │
│          │              │                 │  assistant            │
│           ╰────────────╯                 │    let me check the   │
│            • • •                         │    weather for you.   │
│            ready                         │                       │
│                                          │                       │
└──────────────────────────────────────────┴───────────────────────┘
```

## Usage

### With the demo

```bash
python tools/lfm2_tool_aware/demo_blip_tool_dispatch.py \
  --finetuned-dir tools/lfm2_tool_aware/runs/v4_1/final \
  --eval-jsonl    tools/lfm2_tool_aware/eval_v4.distilled.jsonl \
  --notification  notification.mp3 \
  --visualize
```

The demo prints a URL (default `http://127.0.0.1:7777/`). Open it
before — or any time during — the run; the latest state is replayed
on connect so late joiners aren't stranded.

Override port with `--viz-port 9000`.

### Standalone (no model needed)

The HTML page works on its own — useful for visual tuning. Keyboard
shortcuts simulate state changes:

| Key | State        |
|----:|--------------|
| `1` | idle         |
| `2` | listening    |
| `3` | thinking     |
| `4` | tool_call    |
| `5` | tool_result  |
| `6` | speaking     |
| `7` | error        |
| `␣` | fire burst   |

### From your own script

```python
from orb_visualizer import start, emit, blip

url = start(port=7777)
print(f"open {url}")

emit(state="listening", primary="…", secondary="user is speaking",
     log=("user", "what's the weather in tokyo"))
# ...
emit(state="thinking", primary="…", secondary="thinking")
# ...
blip()                              # fires the radial burst
emit(state="tool_call",
     primary="weather", secondary="calling tool", icon="☀")
# ...
emit(state="tool_result",
     primary="72° sunny", secondary="tokyo returned", icon="✓")
emit(state="speaking", secondary="narrating result")
# ...
emit(state="idle", primary="Hi", secondary="ready",
     log=("assistant", "it's 72 and sunny in tokyo."))
```

## Event schema

`emit(...)` sends a single `update` event with any subset of:

| Field       | Type     | Purpose                                       |
|-------------|----------|-----------------------------------------------|
| `state`     | string   | one of `idle / listening / thinking / tool_call / tool_result / speaking / error` |
| `primary`   | string   | large centre text (morphs in with blur/fade)  |
| `secondary` | string   | small status pill below centre                |
| `icon`      | string   | single glyph rendered before `primary`        |
| `log`       | tuple    | `(role, text)` appended to the transcript     |

Sticky fields (`state`, `primary`, `secondary`, `icon`) are snapshotted
server-side so newly-connecting browsers see the current state
immediately. `log` is append-only.

`blip()` is a transient `blip` event — fires the radial burst
animation without changing any sticky state.

### Live audio: `audio_level(samples_or_rms, source="out")`

Drives the orb's waveform amplitude and the subtle whole-orb pulse from
real audio energy. Call once per chunk as you write to the speaker
(`source="out"`) or as you play back user audio (`source="in"`).

```python
from orb_visualizer import audio_level

# Either pass raw float samples (RMS computed server-side) …
audio_level(pcm_chunk_float32, source="out")
# … or a precomputed RMS in [0, 1].
audio_level(0.42, source="in")
```

- **Throttled** per source to ~35 Hz; extra calls are dropped silently,
  so you can call it from tight per-chunk loops without flooding SSE.
- Two independent sources (`"in"`, `"out"`) so the browser knows which
  amplitude to read given the current state (`listening` → `in`,
  everything else → `out`).
- The browser **interpolates** between samples and decays toward zero
  over ~2 s when calls stop — wave settles smoothly.

## Architecture

- **stdlib SSE server** (`server.py`) — `ThreadingHTTPServer` in a
  daemon thread, one queue per client, replayable latest-state snapshot
- **single self-contained HTML** (`orb.html`) — CSS animations + a
  small canvas waveform; no build step, no JS framework
- **no extra deps** — runs on a vanilla `python` install

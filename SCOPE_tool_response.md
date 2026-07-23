# `tool_response` synth pass — scope

## What it teaches the model

A separate generation contour: **assistant turn begins with prefilled
text + `<|text_end|>`, then audio_out**. The model already learns
`tool_match` (autonomous ack: interleaved text+audio with blip prefix
on the audio). `tool_response` adds the post-execution case where an
upstream Instruct LLM owns the text and the audio model is reduced to
a context-aware TTS.

```
tool_match  (existing):  header → 6 text → 12 audio → 6 text → 12 audio → ...
                         model emits ack + blip autonomously

tool_response  (new):    header → all text → <|text_end|> → <|audio_start|>
                                → all audio → <|im_end|>
                         text is prefilled at inference; model emits audio only
```

The model picks between the two by **inspecting whether the assistant
turn already contains text tokens** before it starts generating. That
signal is implicit in the chat state — no flag needed at inference.

## Turn shape per row

```
system     [ TextSegment(system_prompt_with_tools) ]
user       [ AudioSegment(user_audio_bytes) ]
assistant  [ TextSegment(response_text + "<|text_end|>"),
             AudioSegment(response_audio_bytes) ]
```

Important contrasts with `tool_match`:

| Aspect | tool_match | tool_response |
|---|---|---|
| segment | `InterleavedSegment` | `[TextSegment, AudioSegment]` |
| text terminator | mapper auto-adds `<|text_end|>` | we add it on the TextSegment manually |
| blip prefix on audio | YES (v4.1) | **NO** — this is post-execution, the coordinator already fired the tool |
| tense | future / in-progress only | **past-OK** (action complete); see below |

## Tense: response IS allowed to be past-completion

The `ack_tense` rule (memory note `project_ack_tense`) only constrains
the ack:

| | acknowledgement (tool_match) | response (tool_response) |
|---|---|---|
| "I'll set your alarm." | ✓ correct | ✗ would mean tool hasn't run |
| "Alarm set for 7am." | ✗ wrong tense | ✓ correct — tool has run |
| "Setting that alarm now." | ✓ correct | ✓ also fine (action just completed) |
| "Started a 10-minute timer." | ✗ | ✓ |
| "Now playing lo-fi music." | ✓ | ✓ |
| "Reminder added for tomorrow." | ✗ | ✓ |

The synth pass for `tool_response` must therefore have its own
template/rewriter system that allows (or even prefers) past-tense
completion phrasings.

## Response text — how it gets generated

Three layers per row:

1. **Pick a query + tool** from the existing `tool_match` query pool.
   We reuse the same scenarios + query templates so the user audio
   cache hits.

2. **Synthesize a plausible tool result** as a structured object:

   ```json
   { "scenario": "weather",
     "tool": "weather",
     "args":   { "location": "tokyo" },
     "result": { "temp_c": 22, "condition": "sunny",
                 "high_c": 26, "low_c": 17 } }
   ```

   These are per-scenario template generators with light random
   variation — same idea as the existing `synth_dataset.py` query
   templates. Don't use a real API.

3. **LLM-rewrite the result into a spoken response** using the
   existing LFM2.5-1.2B-Instruct rewriter on a new system prompt
   tuned for short post-tool responses:

   ```
   user: tool=weather  args={location: tokyo}
         result={temp_c: 22, condition: sunny, ...}
         Write the assistant's spoken response to the user
         based on this result. Past-OK. Under 18 words.
         No markdown. End with a period.
   ```

   Opener-locking still applies (same prefix-injection trick as the
   ack rewriter) so the dataset has variety: "weather in tokyo is",
   "you've got", "it's", "looks like", "the forecast shows", etc.

## Per-scenario result schemas (sketch)

```
weather       { temp_c, condition, high_c, low_c }
alarm         { time, day, label?, action: set|cancel }
timer         { duration_min, action: start|pause|cancel }
reminder      { text, when }
calendar      { events: [{title, when, with?}] | "no events" }
music         { track, artist? } | { action: pause|skip|resume }
news          { headlines: [str, str, str] }
search        { topline, source? }
maps          { destination, eta_min, route_summary }
traffic       { route, status: clear|moderate|heavy, eta_delta_min }
translate     { from_lang, to_lang, source, translation }
stock         { ticker, price, change_pct }
sports        { team_or_event, score_or_outcome }
recipe        { dish, prep_min, key_ingredients: [..3..] }
iot_lights    { room, action: on|off|dim, level? }
iot_thermostat{ temp_target, action: set|inc|dec }
email         { count, sender_preview? } | { sent: bool, to: name }
call          { contact, action: dialing|ended }
shopping      { item, status: shipped|delivered|reordered, eta? }
transport     { mode, eta_min, fare? }
```

(20 scenarios same as ack pipeline → cache-warm.)

## Audio side — response audio rendering

Render `response_text` through Kokoro to `assistant_audio_dir`, same
mechanism as the ack pipeline. The cache key already includes
`voice|text`, so new texts naturally miss; same voice (`am_adam`)
keeps speaker continuity with the ack training set.

**No blip prepended.** The blip is for ack-detection only — the
coordinator already knows the tool fired; emitting a blip in the
response audio would create false-positive triggers.

## Pipeline changes

### stage 1 (`synth_dataset.py`)

Add a `tool_response` branch that, for each row:

- samples `(scenario, query)` from the existing pool (so user audio
  is cache-hit-eligible)
- builds the system prompt the same way (with the matching tool
  listed — the model needs to see the tool to know which response
  schema applies)
- synthesizes a result object (new `RESULT_TEMPLATES` registry)
- emits the row with class `tool_response` and an extra
  `tool_result` field for downstream debugging

### stage 2 (`rewrite_targets.py`)

Branch on `row["class"]`:

- `tool_match` → existing ack rewriter (future-tense, opener-locked)
- `tool_response` → NEW response rewriter (past-OK, opener-locked,
  injects the structured result into the user prompt)
- others → passthrough as before

Add a separate cache file (`rewrite_response.cache.json`) so the two
rewriter system prompts can't collide on cache keys.

### stage 3 (`tts_user_audio.py`)

No change — user-side audio is the same regardless of class.

### stage 4 (`preprocess_for_lfm2.py`)

Branch on `row["class"]`:

- `tool_response` → assistant content = `[TextSegment(text + "<|text_end|>"),
  AudioSegment(audio_bytes)]`, **no blip prepend**
- everything else → existing InterleavedSegment path with the v4.1
  blip-on-`tool_match` behavior

### training driver

No change. The mapper produces the same `LFM2AudioTrainingSample`
features either way; the supervision_mask covers both contours.

## Class balance / scale

Recommended addition: **~800–1200 tool_response rows** on top of the
existing v1 dataset (3000 rows). Final mix:

```
tool_match     1216    32%
tool_response  ~1000   26%   ← new
tool_miss       552    14%
general         752    20%
chitchat        480     8%
─────────────  ────
total          ~4000
```

`tool_response` ≈ same magnitude as `tool_match`. The model needs
roughly equal exposure to both ack and response contours since both
need to fire reliably; under-counting the response class teaches it
that prefilled-text is unusual and may cause it to insert text
tokens during the audio block.

## Open questions worth deciding before implementation

1. **Eval split** — should `tool_response` use a separate eval shard
   (different seed, smaller n) like the existing classes? Yes, same
   pattern.
2. **Per-scenario result diversity** — single template per scenario
   vs. multiple variants. Multiple is better; ack pipeline does the
   same.
3. **Voice for response audio** — keep `am_adam` (same as ack
   assistant voice)? Yes, otherwise speaker identity flickers
   between ack and response in the same conversation.
4. **Smoke validation** — needs a new test that:
   - puts prefilled text in the assistant turn (`chat.new_turn("assistant"); chat.add_text(response_text + "<|text_end|>")`)
   - calls `generate_interleaved` and confirms only audio tokens are emitted (no text tokens after the prefill)
   - decodes the audio and verifies it's intelligible speech of the prefilled text
5. **Multi-turn samples?** — Skip for v0. A real conversation has
   user→ack→tool→response→…, but the model only needs to learn the
   two contours; it doesn't need to see them stitched. Single-turn
   `tool_response` samples are sufficient.

## Implementation order

1. `synth_dataset.py` — `RESULT_TEMPLATES` + `gen_tool_response()` +
   class-balance dial.
2. `rewrite_targets.py` — second rewriter system prompt + class branch.
3. `preprocess_for_lfm2.py` — class-aware assistant content branch
   (no blip on `tool_response`).
4. Re-run all four stages at the same scale we used for v1.
5. Retrain v2 (560 steps, same hyperparams).
6. Smoke-test BOTH contours:
   - tool_match → verify blip + ack still fire correctly
   - tool_response → prefill text and confirm audio-only continuation

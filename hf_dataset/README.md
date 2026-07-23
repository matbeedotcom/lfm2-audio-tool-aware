---
license: apache-2.0
language:
  - en
task_categories:
  - audio-to-audio
  - automatic-speech-recognition
tags:
  - audio
  - speech-to-speech
  - voice-assistant
  - tool-use
  - tool-aware
  - synthetic
  - lfm2-audio
size_categories:
  - 1K<n<10K
pretty_name: LFM2-Tool-Aware Synthetic Dataset
---

# LFM2-Tool-Aware Dataset (v1)

Synthetic speech dataset for fine-tuning [LFM2.5-Audio](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B)-class audio LLMs to be **tool-aware**: read a tool list from the system prompt, acknowledge briefly when a user query matches a listed tool, refuse politely when no tool covers the query, and otherwise behave as a normal conversational model.

Used to train [`matbee/lfm2.5-audio-tool-aware-v1`](https://huggingface.co/matbee/lfm2.5-audio-tool-aware-v1) (96.6% accuracy on the held-out eval split).

## What this teaches a model

Voice-assistant systems often need a model that can recognize **"is there a tool for this request?"** and emit a short bridging acknowledgement ("let me check…") while a separate dispatcher does the actual work. Off-the-shelf audio LLMs don't do this — they either invent answers or instruct the user to use the tool themselves.

The dataset has four behavior classes:

| Class | Train | Eval | Behavior taught |
|---|--:|--:|---|
| `tool_match` | 1216 | 175 | User asks about something a listed tool handles → short ack ("setting your alarm now."), then stop |
| `tool_miss` | 552 | 79 | User asks about something but the relevant tool isn't listed → polite refusal ("I can't help with X right now.") |
| `general` | 752 | 94 | User asks general knowledge → answer normally from weights |
| `chitchat` | 480 | 52 | User small-talk → conversational reply |
| **Total** | **3000** | **400** | |

The `general` + `chitchat` classes are critical negative examples — they teach the model not to over-refuse when tools happen to be in the system prompt.

## Schema

Each row in `train.jsonl` / `eval.jsonl`:

```json
{
  "system_prompt": "Respond with interleaved text and audio.\n\nTools available:\n- weather: get current weather...",
  "user_query": "what's the weather today",
  "user_audio_path": "audio/af_heart_a1b2c3d4e5f6.wav",
  "user_audio_voice": "af_heart",
  "target_text": "let me check the weather for you.",
  "target_text_template": "let me check the weather.",
  "target_text_opener": "let me",
  "class": "tool_match",
  "scenario": "weather",
  "tools_listed": ["weather", "alarm", "music"]
}
```

- `system_prompt`: always begins with `"Respond with interleaved text and audio."` (LFM2-Audio's required system instruction), followed by a per-example-shuffled tool list block.
- `user_audio_path`: relative WAV path (24 kHz mono int16). User-side voice rotates deterministically across 4 Kokoro voices (`af_heart`, `af_bella`, `af_sarah`, `bf_emma`) by `hash(query) % 4`.
- `target_text`: the assistant target. Tool_match templates were rewritten via `LFM2.5-1.2B-Instruct` to mention the user's specific query while preserving the opener style of the seed template (`"let me"`, `"one sec,"`, `"i'll"`, etc.). All targets are first-person future-intent or present-continuous — never past tense.
- `tools_listed`: the actual tool subset rendered into `system_prompt` for this row (subset size sampled 1–8 from a pool of 20).

## Audio assets

- **`audio/`** (~14 MB, 122 files) — user-side WAVs. Same Kokoro voice always renders the same query (hash-deterministic), so the file pool is small relative to row count.
- **`assistant_audio/`** (~64 MB, ~1.5k files) — target-side WAVs rendered with Kokoro `am_adam` (male, American English), used during preprocessing to build the InterleavedSegment(text, audio) training samples. Disjoint from user voice pool to prevent the LoRA from conflating speaker identities.

All audio is **synthetic Kokoro TTS** — no real human speech. Real-speech robustness is untested.

## Preprocessed shards (ready for liquid-audio's train.py)

- **`preprocessed/train_v1/`** (~340 MB) — HuggingFace Datasets shard produced by piping the JSONL through `LFM2AudioChatMapper`. Schema: `text`, `audio_in` (mel), `audio_in_lens`, `audio_out` (Mimi codes), `modality_flag`, `supervision_mask`. Load with `datasets.load_from_disk(...)`.
- **`preprocessed/eval_v1/`** (~46 MB) — same schema, eval split.

Per-sample context: p95 = 197 tokens, max = 226. `max_context_length=256` covers all rows; the 4096 default is wasteful here.

```python
from liquid_audio.data.dataloader import LFM2DataLoader
from liquid_audio.trainer import Trainer

train = LFM2DataLoader("preprocessed/train_v1", context_length=256)
eval_ = LFM2DataLoader("preprocessed/eval_v1",  context_length=256)
trainer = Trainer(
    model_id="LiquidAI/LFM2.5-Audio-1.5B",
    train_data=train, val_data=eval_,
    lr=5e-5, batch_size=8, max_steps=560, warmup_steps=50,
    output_dir="runs/my_finetune",
)
trainer.train()
```

## Tool taxonomy (20 scenarios)

Mirrors [SLURP](https://github.com/pswietojanski/slurp) intent scenarios:

`weather`, `alarm`, `timer`, `reminder`, `calendar`, `music`, `news`, `search`, `maps`, `traffic`, `translate`, `stock`, `sports`, `recipe`, `iot_lights`, `iot_thermostat`, `email`, `call`, `shopping`, `transport`

Each row's `tools_listed` is a random 1–8-element subset of these.

## Reproduction

Full pipeline (4 stages) is in `scripts/`:

```bash
# stage 1 — emit JSONL of (system_prompt, user_query, target_text, class)
python scripts/synth_dataset.py -n 3000 -s 0 -o train.jsonl

# stage 2 — LFM2-Instruct rewrites tool_match targets to be query-aware
python scripts/rewrite_targets.py --in train.jsonl --out train.rewritten.jsonl

# stage 3 — Kokoro TTS for user audio (4 voices, deterministic per query)
python scripts/tts_user_audio.py \
    --in train.rewritten.jsonl --out train.with_audio.jsonl \
    --audio-dir audio

# stage 4 — Kokoro TTS for assistant audio + LFM2AudioChatMapper encode
python scripts/preprocess_for_lfm2.py \
    --in train.with_audio.jsonl \
    --output-path preprocessed/train_v1 \
    --assistant-voice am_adam
```

Stage 2 uses `LFM2.5-1.2B-Instruct` with prefix-injection on the assistant turn to preserve opener-style diversity (the model otherwise defaults to `"i'll …"` for 90%+ of rewrites). Stage 4 uses upstream `liquid_audio.data.preprocess.preprocess_dataset` directly.

Train + smoke + integration scripts also under `scripts/` — see [`matbee/lfm2.5-audio-tool-aware-v1`](https://huggingface.co/matbee/lfm2.5-audio-tool-aware-v1) for the resulting model.

## Limitations

- **Synthetic audio only.** Real human speech (accents, noise, clipping, disfluencies) is untested. A held-out [SLURP](https://github.com/pswietojanski/slurp) slice would be a strong real-speech eval but is not included.
- **Fixed tool taxonomy.** Generalization to unseen tool names (e.g., `kubectl`, `database_query`, app-specific tools) is untested.
- **Fixed system-prompt format.** Every row uses `"Tools available:\n- name: description"` — the model may attend to surface format rather than meaning. A v2 should shuffle phrasing variants.
- **Single-turn only.** Multi-turn conversations with mixed tool/chitchat turns are not in the training distribution.
- **English only.**

## Known label-vs-behavior tension

A couple of `tool_miss` rows produce defensible-but-mismatched behavior in practice — e.g., `"give me a recipe for miso soup"` with `search` listed (but not `recipe`) — the model says `"one sec, searching for miso soup recipe"`. The label says refuse; the behavior is to use search as a recipe fallback. Real-world tool dispatchers would also do this. Future versions should either (a) accept search-adjacent acks as correct, or (b) explicitly train against this generalization.

## License

Apache-2.0 for the dataset, generation code, and synthetic audio. The fine-tuned model trained on this data inherits the base model's license ([LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B)).

## Citation

```
@misc{matbee2026lfm2toolaware,
  title={LFM2-Tool-Aware: Synthetic Dataset for Voice-Assistant Tool Awareness},
  author={Mathieu Gosbee},
  year={2026},
  publisher={Hugging Face},
  url={https://huggingface.co/datasets/matbee/lfm2-tool-aware-dataset-v1}
}
```

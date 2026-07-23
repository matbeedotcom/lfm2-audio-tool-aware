---
license: other
license_name: lfm-open-license-v1.0
license_link: https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B/blob/main/LICENSE
task_categories:
  - audio-to-audio
  - audio-classification
language:
  - en
tags:
  - voice-assistant
  - tool-use
  - tool-aware
  - lfm2-audio
  - speech-to-speech
size_categories:
  - 1K<n<10K
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: eval
        path: eval.jsonl
---

# LFM2 Tool-Aware Dataset (v4)

Training + eval data for the LFM2.5-Audio "tool-aware" fine-tune — see model card at [`matbee/lfm2.5-audio-tool-aware-v4`](https://huggingface.co/matbee/lfm2.5-audio-tool-aware-v4).

The data teaches a single audio LLM to behave correctly in a tool-augmented voice flow **without** needing a separate tool-call classifier. The model decides between four classes from the system prompt:

| Class | Share | When |
|---|---|---|
| `tool_match` | 22% | Requested tool is in `Tools available:` list → emit short ack, stop |
| `tool_result_speak` | 24% | `Known facts you must use…` block injected (turn 2) → narrate the fact |
| `tool_miss` | 28% | Requested tool NOT in the listed set → polite refusal |
| `non_tool` | 26% | Conversational query, no tool implied → free reply |

## Files

| Path | Contents |
|---|---|
| `train.jsonl` | 3000 examples, stage-3.5 output (distilled non_tool targets filled in) |
| `eval.jsonl` | 400 examples (seed=1) — held-out split |
| `non_tool_queries.json` | DailyDialog-derived pool of 5000 chitchat queries used by stage 1 |
| `scripts/` | Full pipeline reproducible end-to-end |

## Row schema

```jsonc
{
  "system_prompt": "Respond with interleaved text and audio.\n\nTools available:\n- weather: fetch weather\n...",
  "user_query":    "what's the weather like",
  "target_text":   "let me check the weather for you.",   // ack / refusal / narration / chitchat
  "class":         "tool_match",
  "scenario":      "weather",
  "tools_listed":  ["weather", "alarm", "calendar"]
}
```

## Reproducing the data pipeline

```bash
# Stage 0 (one-time): DailyDialog non-tool query pool
python scripts/build_nontool_pool.py

# Stage 1: synth train + eval JSONL
python scripts/synth_dataset.py -n 3000 -s 0 -o train.jsonl
python scripts/synth_dataset.py -n 400  -s 1 -o eval.jsonl

# Stage 2: LFM2-Instruct rewrites tool_match acks (query-aware diversity)
python scripts/rewrite_targets.py --in train.jsonl --out train.rewritten.jsonl
python scripts/rewrite_targets.py --in eval.jsonl  --out eval.rewritten.jsonl

# Stage 3: Kokoro TTS for user audio (4 voices, deterministic per query)
python scripts/tts_user_audio.py --in train.rewritten.jsonl --out train.with_audio.jsonl --audio-dir audio
python scripts/tts_user_audio.py --in eval.rewritten.jsonl  --out eval.with_audio.jsonl  --audio-dir audio

# Stage 3.5: self-distill non_tool targets from BASE LFM2-Audio (no tools in system)
#            sharded across 2 GPUs for parallel speedup
CUDA_VISIBLE_DEVICES=0 python scripts/distill_chitchat_targets.py \
    --in train.with_audio.jsonl --out train.distilled.r0.jsonl \
    --cache distill.cache.r0.json --shard 0/2 &
CUDA_VISIBLE_DEVICES=1 python scripts/distill_chitchat_targets.py \
    --in train.with_audio.jsonl --out train.distilled.r1.jsonl \
    --cache distill.cache.r1.json --shard 1/2 &
wait
# merge per-shard caches + apply to full file:
#   python -c "import json; r0=json.load(open('distill.cache.r0.json')); r1=json.load(open('distill.cache.r1.json')); json.dump({**r0,**r1}, open('distill.cache.merged.json','w'))"
python scripts/distill_chitchat_targets.py \
    --in train.with_audio.jsonl --out train.distilled.jsonl \
    --cache distill.cache.merged.json

# Stage 4: encode assistant audio via Kokoro + Mimi → HF dataset format for liquid-audio
python scripts/preprocess_for_lfm2.py --in train.distilled.jsonl \
    --output-path preprocessed/train --assistant-voice am_adam --max-context-length 512
python scripts/preprocess_for_lfm2.py --in eval.distilled.jsonl \
    --output-path preprocessed/eval  --assistant-voice am_adam --max-context-length 512
```

## Why distilled `non_tool` targets

Hand-written canned chitchat (v1/v2) memorizes specific phrasings and fails on unseen variants — the v2 LoRA hit 100% chitchat eval accuracy but said `"i don't have access to phone calls from here."` when a real user said `"Hello."`

v4 (like v3) fills `non_tool` targets by running the BASE `LFM2.5-Audio-1.5B` model with **no tools in the system prompt** on the same user audio, and saving whatever the base model says. The fine-tune then learns to keep that distribution unchanged when tools appear — the invariant we actually want.

See `scripts/distill_chitchat_targets.py` and the included memory note `feedback_chitchat_distillation`.

## Why the `non_tool` queries come from DailyDialog

40 hand-curated chitchat queries (v1/v2) over-fit the same way. v3/v4 source from `pixelsandpointers/daily_dialog_w_turn_templates` (parquet mirror of DailyDialog), filtered to drop:

- Tool-keyword utterances (`"weather"`, `"alarm"`, etc. — 30+ keywords)
- Command-imperative first verbs (`turn`, `set`, `play`, `call`, …)
- Context-dependent fragments (`"Spring ."`, `"650 Yuan ."`, `"About 6:00 ."` — replies to prior turns in the original dialog)
- Anything without a verb (likely noun-phrase fragments)

After filtering: ~21k unique utterances → 5000 random sample → `non_tool_queries.json`.

## v3 → v4 changes

1. `tool_miss` class share: 14% → 28%
2. Hard-negative `tools_listed`: 60% of `tool_miss` rows include a semantically adjacent tool
3. Refusal templates: 5 → 19 phrasings
4. System-prompt instruction adds explicit "if not listed, decline" clause
5. `non_tool` filter drops context-fragments + requires verb presence

## Evaluation scripts

| Script | What it measures |
|---|---|
| `scripts/smoke_inference.py` + `scripts/score_smoke_eval.py` | Per-class accuracy on the held-out eval (30 rows × 4 classes) |
| `scripts/validate_context_narration.py` | Does the model speak `set_context()`-injected facts on turn 2 |
| `scripts/validate_narration_novel.py` | Faithful vs memorized narration on OOD facts (95% / 0% on v4) |
| `scripts/test_blip_feasibility.py` | Mimi codec round-trip test for v5 audio-trigger experiment |

## License

Same as the base model: [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B/blob/main/LICENSE).

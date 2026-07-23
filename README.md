# lfm2-audio-tool-aware

Finetuning + inference code for teaching [LFM2.5-Audio](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B)
tool-awareness: the model learns to (a) emit a known audio "blip" codeword as the
first frames of every tool-call turn so a coordinator can dispatch tools in parallel,
and (b) distinguish tool vs. non-tool queries and narrate injected tool results.

## Fine-tuned weights

The fine-tuned checkpoint is hosted on HuggingFace and can be referenced directly by repo id:

```
matbee/lfm2.5-audio-tool-aware-v4.1
```

All inference/validation scripts accept this as `--finetuned-dir` (or `--hf-repo` for
`integration_test.py`). A local `runs/<v>/final` dir containing `model.safetensors`
still works and is overlaid on the base model as before — the loader auto-detects
which you mean.

## Running

These scripts import `liquid_audio` (the LFM2-Audio backend) and the `remotemedia`
SDK. The original environment was the `lfm2-tool-aware` conda env with the
`remotemedia` client checkout on `PYTHONPATH`:

```bash
conda activate lfm2-tool-aware
export PYTHONPATH=/path/to/remotemedia-old/clients/python

# Local checkpoint (overlay on base model):
python smoke_inference.py \
    --finetuned-dir runs/v1/final \
    --eval-jsonl    eval_v1.with_audio.jsonl \
    --n-per-class 3

# HuggingFace-hosted checkpoint:
python smoke_inference.py \
    --finetuned-dir matbee/lfm2.5-audio-tool-aware-v4.1 \
    --eval-jsonl    eval_v1.with_audio.jsonl \
    --n-per-class 3
```

## Layout

- `preprocess_for_lfm2.py` — stage-4 dataset preprocessing (root + `hf_dataset*/scripts`).
- `smoke_inference.py` / `integration_test.py` — inference smoke tests (local dir or HF repo).
- `validate_*.py` — behavior validation (tool-match narration, blip codeword emission, novelty).
- `demo_blip_tool_dispatch.py` — scripted demo of blip-detected parallel tool dispatch.
- `hf_dataset*/` — dataset variants (jsonl + build scripts).
- `audio/`, `assistant_audio/`, `runs/`, `preprocessed/` are excluded from this repo
  (large / regenerable); pull the checkpoint from the HF repo above.

"""
Stage 5 — training driver.

Thin wrapper over ``liquid_audio.trainer.Trainer`` that wires our
preprocessed train + eval shards together, exposes the knobs that
matter for a tool-awareness fine-tune, and ships sensible defaults
for a single-node 4090 box (DDP-aware via ``accelerate launch``).

The upstream Trainer is a full-fine-tune over all 1.5B params in bf16
(mixed precision). On a 4090 (24 GB) the per-GPU footprint at
batch_size≈4–8 / context_length=256 is roughly:

    params bf16             ~3 GB
    grads bf16              ~3 GB
    AdamW state (m, v fp32) ~12 GB
    activations             ~2 GB
                            ─────
                            ~20 GB

So one 4090 holds the whole job; a second 4090 doubles effective
batch via DDP without changing per-GPU memory.

## Launch

  Single GPU:
    /home/.../envs/lfm2-tool-aware/bin/python \\
        tools/lfm2_tool_aware/train_lfm2_tool_aware.py

  Dual 4090 (DDP):
    /home/.../envs/lfm2-tool-aware/bin/accelerate launch \\
        --num_processes=2 --multi_gpu \\
        --mixed_precision=bf16 \\
        tools/lfm2_tool_aware/train_lfm2_tool_aware.py

  Default knobs target ~3 epochs over 3000 train rows at effective batch
  16 (bs=8 × 2 GPUs) ≈ 560 steps. Override via flags as needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from liquid_audio.data.dataloader import LFM2DataLoader
from liquid_audio.trainer import Trainer


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN = REPO_ROOT / "tools/lfm2_tool_aware/preprocessed/train_v1"
DEFAULT_EVAL = REPO_ROOT / "tools/lfm2_tool_aware/preprocessed/eval_v1"
DEFAULT_OUT = REPO_ROOT / "tools/lfm2_tool_aware/runs/v1"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default="LiquidAI/LFM2.5-Audio-1.5B")
    ap.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN,
                    help="path to preprocessed train shard (stage 4 output)")
    ap.add_argument("--eval-data", type=Path, default=DEFAULT_EVAL,
                    help="path to preprocessed eval shard; pass empty string "
                         "to disable validation")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT,
                    help="where checkpoints + final weights land")

    # Context budget. p95 across our dataset is 197 tokens; 256 leaves
    # ~30% headroom. Don't drop below this without re-running the
    # max-len audit in tools/lfm2_tool_aware/preprocess_for_lfm2.py.
    ap.add_argument("--context-length", type=int, default=256)

    # Batch & schedule. 3000 train rows / bs_eff=16 ≈ 188 steps/epoch.
    # 560 steps ≈ 3 epochs — about right for a narrow behavior LoRA-
    # adjacent fine-tune.
    ap.add_argument("--batch-size", type=int, default=8,
                    help="per-GPU batch size")
    ap.add_argument("--max-steps", type=int, default=560)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-5,
                    help="lower than upstream's 1e-4 — full FT of a "
                         "pretrained 1.5B audio model is sensitive; "
                         "behavior-style tweaks land at 3-5e-5.")

    ap.add_argument("--num-workers", type=int, default=4,
                    help="DataLoader workers per process")
    ap.add_argument("--logging-interval", type=int, default=10)
    ap.add_argument("--save-interval", type=int, default=200)
    ap.add_argument("--val-interval", type=int, default=50)
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if not args.train_data.exists():
        raise FileNotFoundError(
            f"train data not found at {args.train_data}. Run stage 4 "
            "(preprocess_for_lfm2.py) first."
        )
    train_data = LFM2DataLoader(
        dataset_path=str(args.train_data),
        context_length=args.context_length,
    )

    val_data = None
    if args.eval_data and str(args.eval_data):
        if args.eval_data.exists():
            val_data = LFM2DataLoader(
                dataset_path=str(args.eval_data),
                context_length=args.context_length,
            )
        else:
            print(
                f"[train] WARNING: --eval-data {args.eval_data} does not "
                "exist — running without validation."
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model_id=args.model_id,
        train_data=train_data,
        val_data=val_data,
        lr=args.lr,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        dataloader_num_workers=args.num_workers,
        logging_interval=args.logging_interval,
        save_interval=args.save_interval,
        val_interval=args.val_interval,
        output_dir=str(args.output_dir),
    )
    trainer.train()


if __name__ == "__main__":
    main()

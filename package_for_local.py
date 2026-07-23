"""
Turn `runs/v1/final/` into a complete local HF-format checkpoint dir.

The Trainer's `accelerate.save_model(...)` only writes `model.safetensors`
— no `config.json`, no tokenizer, no preprocessor configs. That's fine
for `smoke_inference.py` which overlays the state dict onto a base
LFM2-Audio architecture, but the runtime's `LFM2AudioNode.initialize()`
calls `LFM2AudioProcessor.from_pretrained(hf_repo)` and
`LFM2AudioModel.from_pretrained(hf_repo)` straight against `hf_repo`,
so it needs every file present in the checkpoint.

This script copies the non-weight files from the original HF cache of
`LiquidAI/LFM2.5-Audio-1.5B` into the fine-tune dir, then verifies that
`LFM2AudioModel.from_pretrained(<dir>)` can load it.

Usage:
  python package_for_local.py \\
      --finetune-dir tools/lfm2_tool_aware/runs/v1/final \\
      --base-repo    LiquidAI/LFM2.5-Audio-1.5B
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

logger = logging.getLogger("package_for_local")


# `model.safetensors` is the LLM weights — we already have the
# fine-tuned version. Skip it on copy; everything else from the snapshot
# we need verbatim.
SKIP_FILES = {"model.safetensors"}
SKIP_FILE_SUFFIXES = (".md", "LICENSE")


def snapshot_dir(repo_id: str) -> Path:
    """Resolve the local HF-cache snapshot dir for a given repo id."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=repo_id)
    return Path(path)


def copy_snapshot_tree(src_dir: Path, dst_dir: Path) -> list[str]:
    """
    Mirror src_dir → dst_dir, skipping the fine-tuned weight file we
    already have. Handles subdirectories (`audio_detokenizer/`).

    Returns a flat list of relative paths actually copied.
    """
    copied: list[str] = []
    for src in src_dir.rglob("*"):
        rel = src.relative_to(src_dir)
        if str(rel) in SKIP_FILES:
            continue
        if any(str(rel).endswith(s) for s in SKIP_FILE_SUFFIXES):
            continue
        dst = dst_dir / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        if dst.exists():
            logger.info("skip %s (already present)", rel)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Resolve symlinks — the HF cache stores blobs via symlink, and
        # downstream tools tolerate either, but copying the resolved
        # file makes the packaged dir self-contained / portable.
        real = src.resolve()
        shutil.copy2(real, dst)
        copied.append(str(rel))
        logger.info("copied %s (%d bytes)", rel, dst.stat().st_size)
    return copied


def verify_load(finetune_dir: Path) -> None:
    """Smoke-load the packaged dir to confirm it's a valid HF checkpoint.

    liquid-audio's `LFM2AudioProcessor.from_pretrained` validates the
    first arg as an HF repo id when given a `str` — passing a `Path`
    routes it to the local-path branch of `get_model_dir` and skips
    that validation. We do the same downstream in `LFM2AudioNode`.
    """
    import torch
    from liquid_audio import LFM2AudioModel, LFM2AudioProcessor

    local = finetune_dir.resolve()

    logger.info("verifying: LFM2AudioProcessor.from_pretrained(Path(%s))", local)
    proc = LFM2AudioProcessor.from_pretrained(local, device="cpu").eval()
    logger.info("processor OK (mimi sample_rate=%s)", proc.mimi.sample_rate)

    logger.info("verifying: LFM2AudioModel.from_pretrained(Path(%s))", local)
    model = LFM2AudioModel.from_pretrained(local, device="cpu", dtype=torch.float32)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("model OK (%.1fM params)", n_params / 1e6)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finetune-dir", type=Path,
                    default=Path("tools/lfm2_tool_aware/runs/v1/final"),
                    help="dir containing accelerate-saved model.safetensors")
    ap.add_argument("--base-repo", default="LiquidAI/LFM2.5-Audio-1.5B",
                    help="HF repo to copy non-weight files from")
    ap.add_argument("--skip-verify", action="store_true",
                    help="don't load the packaged dir at the end")
    args = ap.parse_args()

    if not args.finetune_dir.exists():
        raise SystemExit(f"--finetune-dir does not exist: {args.finetune_dir}")
    if not (args.finetune_dir / "model.safetensors").exists():
        raise SystemExit(
            f"no model.safetensors in {args.finetune_dir} — did training "
            "finish?"
        )

    logger.info("resolving base-repo snapshot: %s", args.base_repo)
    src = snapshot_dir(args.base_repo)
    logger.info("base snapshot: %s", src)

    copied = copy_snapshot_tree(src, args.finetune_dir)
    if not copied:
        logger.info("nothing to copy — checkpoint already complete")
    else:
        logger.info("copied %d files: %s", len(copied), copied)

    if not args.skip_verify:
        verify_load(args.finetune_dir)

    logger.info("done — point hf_repo at %s", args.finetune_dir.resolve())


if __name__ == "__main__":
    main()

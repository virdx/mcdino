"""Train one point of Fig. 2d: LLD-MMRI at one fusion depth.

The backbone is DINOv3 ViT-L/16 (L = 24); Fig. 2d sweeps the fusion depth k
from early (``k = 0``) to late (``k = 24``) fusion. All other settings are the
mcDINO recipe.

A run trains on all folds but ``--fold`` and keeps the checkpoint with the
best macro-F1 of the EMA weights on ``--fold``.

Usage, from ``experiments/``::

    python -m lld_mmri.run --fusion-depth 12
"""

import argparse
import json
from pathlib import Path

from lld_mmri.volumes import CLASSES, N_FOLDS, PHASES, LLDVolumes
from mcdino import default_config
from mcdino.backbone import DINO_NUM_BLOCKS
from mcdino.config import LoRA, McDINOConfig
from mcdino.train import McDINOModule, TrainConfig, evaluate, fit

BATCH_SIZE = 8  # per optimizer step


def model_config(k: int) -> McDINOConfig:
    """The recipe for the 8 phases and 7 classes, at fusion depth ``k``."""
    config = default_config(
        channels=PHASES, spatial_dims=3, task="cls", num_classes=len(CLASSES)
    )
    # Early fusion has a new 8-channel patch embedding, which must train.
    encoder = config.encoder.model_copy(
        update={"fusion_depth": k, "finetune": LoRA(train_patch_embed=k == 0)}
    )
    return config.model_copy(update={"encoder": encoder})


def run(k: int, fold: int, out_dir: Path, train: TrainConfig) -> dict[str, float]:
    train = train.model_copy(
        update={
            "out_dir": str(out_dir),
            "monitor": "val_ema/cls/f1",
            "monitor_mode": "max",
        }
    )
    fit(
        model_config(k),
        LLDVolumes(fold, "train", augment=True),
        LLDVolumes(fold, "val"),
        train_config=train,
        accumulate_grad_batches=BATCH_SIZE // train.batch_size,
        devices=1,  # a batch of 8 volumes, every validation case once
    )
    best = McDINOModule.load_from_checkpoint(out_dir / "best.ckpt")
    metrics = evaluate(best, LLDVolumes(fold, "val"), devices=1)
    # evaluate() names its stage "test"; here it is the validation fold.
    return {"val" + name.removeprefix("test"): v for name, v in metrics.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--fusion-depth",
        type=int,
        required=True,
        choices=range(DINO_NUM_BLOCKS["dino_large"] + 1),
        metavar="K",
        help="k: 0 early, 24 late fusion",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        choices=range(N_FOLDS),
        help="default: %(default)s",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="default: runs/lld_mmri_f<fold>_k<K>"
    )
    parser.add_argument("--epochs", type=int, default=300, help="default: %(default)s")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        choices=[1, 2, 4, 8],
        help=f"per GPU step; gradients accumulate to {BATCH_SIZE}, default: "
        "%(default)s",
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="data loaders, default: %(default)s"
    )
    args = parser.parse_args()

    out = args.out or Path("runs") / f"lld_mmri_f{args.fold}_k{args.fusion_depth}"
    metrics = run(
        args.fusion_depth,
        args.fold,
        out,
        TrainConfig(
            epochs=args.epochs, batch_size=args.batch_size, num_workers=args.workers
        ),
    )
    (out / "val_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

"""Train mcDINO on MAMA-MIA (breast tumour segmentation): one validation fold.

The model is the paper recipe for segmentation (DINOv3 ViT-L/16, fusion after
block 12 of 24, U-Net head with deep supervision), trained on random patches of
nnU-Net's preprocessed volumes (the plan's 56 x 192 x 192 patch) with nnU-Net's
sampling and augmentation. The budget is that of the baselines, 1,000 nnU-Net
epochs of 250 steps x 2 patches: one epoch here is one patch per training case,
so a run has round(1,000 x 500 / training cases) epochs. The input is not
z-scored again (``TrainConfig.zscore=False``): nnU-Net's preprocessing z-scored
each phase.

The main and the EMA weights are scored 20 times, evenly spaced over the
run, with the tumour Dice on each case's native grid (:mod:`mamamia.evaluate`).

Usage, from ``experiments/``::

    python -m mamamia.run --fold 1
"""

import argparse
import json
from pathlib import Path

from mamamia.evaluate import WEIGHTS, MamaMiaEvaluation
from mamamia.volumes import (
    CHANNELS,
    CLASSES,
    N_FOLDS,
    PREPROCESSED,
    MamaMiaPatches,
    fold_cases,
    plans_config,
)
from mcdino import default_config
from mcdino.config import McDINOConfig
from mcdino.train import TrainConfig, fit

BATCH_SIZE = 8  # patches per optimizer step
NNUNET_SAMPLES_PER_EPOCH = 250 * 2  # one nnU-Net epoch: 250 steps x 2 patches
GRAD_CLIP = 12.0  # as in nnU-Net; TrainConfig's default is 1
EVALUATIONS = 20


def model_config() -> McDINOConfig:
    return default_config(
        channels=CHANNELS, spatial_dims=3, task="seg", num_classes=len(CLASSES)
    )


def budget_epochs(n_train: int, nnunet_epochs: int = 1000) -> int:
    """Epochs of one patch per training case for the patches of
    ``nnunet_epochs`` nnU-Net epochs."""
    return max(1, round(nnunet_epochs * NNUNET_SAMPLES_PER_EPOCH / n_train))


def eval_epochs(epochs: int, evaluations: int) -> set[int]:
    """``evaluations`` epochs (1-based), evenly spaced, the last one included."""
    return {max(1, round(epochs * i / evaluations)) for i in range(1, evaluations + 1)}


def run(
    preprocessed: Path,
    fold: int,
    out_dir: Path,
    patch: tuple[int, ...],
    train: TrainConfig,
    evaluations: int = EVALUATIONS,
) -> list[dict]:
    """Train from scratch, and return the Dice of every evaluation."""
    if (out_dir / "val_metrics.jsonl").exists() or (out_dir / "last.ckpt").exists():
        raise FileExistsError(f"{out_dir} holds an earlier run; use another --out")
    out_dir.mkdir(parents=True, exist_ok=True)
    train = train.model_copy(update={"out_dir": str(out_dir), "zscore": False})
    evaluation = MamaMiaEvaluation(
        preprocessed, fold, out_dir, patch, eval_epochs(train.epochs, evaluations)
    )
    fit(
        model_config(),
        MamaMiaPatches(preprocessed, fold, patch),
        None,
        train_config=train,
        callbacks=[evaluation],
        accumulate_grad_batches=BATCH_SIZE // train.batch_size,
        devices=1,
    )
    return evaluation.history()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        choices=range(N_FOLDS),
        help="validation fold, default: %(default)s",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="default: runs/mamamia_f<fold>"
    )
    parser.add_argument(
        "--nnunet-epochs",
        type=int,
        default=1000,
        help="budget in nnU-Net epochs (250 steps x 2 patches), default: %(default)s",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        choices=[1, 2, 4, 8],
        help=f"per GPU step; gradients accumulate to {BATCH_SIZE}, default: "
        "%(default)s",
    )
    parser.add_argument(
        "--workers", type=int, default=16, help="data loaders, default: %(default)s"
    )
    parser.add_argument(
        "--preprocessed",
        type=Path,
        default=PREPROCESSED,
        help="nnU-Net's preprocessed dataset, default: %(default)s",
    )
    args = parser.parse_args()

    n_train = len(fold_cases(args.preprocessed, args.fold, "train"))
    patch = tuple(plans_config(args.preprocessed)["patch_size"])
    out = args.out or Path("runs") / f"mamamia_f{args.fold}"
    history = run(
        args.preprocessed,
        args.fold,
        out,
        patch,
        TrainConfig(
            epochs=budget_epochs(n_train, args.nnunet_epochs),
            batch_size=args.batch_size,
            num_workers=args.workers,
            grad_clip=GRAD_CLIP,
        ),
    )
    print(json.dumps(history, indent=2))
    # The best of the 20 evaluations of both weights on this validation fold; the
    # paper takes the evaluation that is best on the mean over its folds.
    best = max((row[w], w, row["epoch"]) for row in history for w in WEIGHTS)
    print(f"best evaluation: Dice {best[0]:.4f} ({best[1]} weights, epoch {best[2]})")

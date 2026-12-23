"""Train mcDINO on PI-CAI (csPCa classification): one validation fold.

The model is the paper recipe for classification (DINOv3 ViT-L/16, fusion
after block 12 of 24, gated attention pooling over the slices), trained on
centre crops of nnU-Net's preprocessed volumes with nnU-Net's augmentation. The
budget is that of the baselines, 1,000 nnU-Net epochs of 250 steps x 2
patches: one epoch here is one volume per training case, so a run has
round(1,000 x 500 / training cases) epochs.

The validation fold is scored 20 times, evenly spaced over the run, and the
checkpoint with the best AUROC of the EMA weights is kept.

Usage, from ``experiments/``::

    python -m picai.run --fold 0
"""

import argparse
import json
from pathlib import Path

from lightning.pytorch.loggers import CSVLogger

from mcdino import default_config
from mcdino.config import McDINOConfig
from mcdino.train import TrainConfig, evaluate, fit
from picai.volumes import CHANNELS, CLASSES, DATA_DIR, N_FOLDS, PicaiVolumes

BATCH_SIZE = 8  # volumes per optimizer step
NNUNET_SAMPLES_PER_EPOCH = 250 * 2  # one nnU-Net epoch: 250 steps x 2 patches
EVALUATIONS = 20


def model_config() -> McDINOConfig:
    return default_config(
        channels=CHANNELS, spatial_dims=3, task="cls", num_classes=len(CLASSES)
    )


def budget_epochs(n_train: int, nnunet_epochs: int = 1000) -> int:
    """Epochs of one volume per training case for the samples of
    ``nnunet_epochs`` nnU-Net epochs."""
    return max(1, round(nnunet_epochs * NNUNET_SAMPLES_PER_EPOCH / n_train))


def run(
    fold: int,
    out_dir: Path,
    train: TrainConfig,
    evaluations: int = EVALUATIONS,
    data_dir: Path = DATA_DIR,
) -> dict[str, float]:
    """Train from scratch on the other folds, and return the metrics of the
    best checkpoint on the validation fold."""
    if (out_dir / "last.ckpt").exists():
        raise FileExistsError(f"{out_dir} holds an earlier run; use another --out")
    train = train.model_copy(
        update={
            "out_dir": str(out_dir),
            "monitor": "val_ema/cls/auroc",
            "monitor_mode": "max",
        }
    )
    train_set = PicaiVolumes(fold, "train", augment=True, data_dir=data_dir)
    # The training loader drops the last incomplete batch.
    batches = train.epochs * (len(train_set) // train.batch_size)
    best = fit(
        model_config(),
        train_set,
        PicaiVolumes(fold, "val", data_dir=data_dir),
        train_config=train,
        accumulate_grad_batches=BATCH_SIZE // train.batch_size,
        devices=1,
        # validation every 1/20 of the training batches, across epochs
        check_val_every_n_epoch=None,
        val_check_interval=max(1, batches // evaluations),
        # a CSV of every evaluation, also where TensorBoard is installed
        logger=CSVLogger(out_dir),
    )
    metrics = evaluate(best, PicaiVolumes(fold, "val", data_dir=data_dir), devices=1)
    # evaluate() names its stage "test"; here it is the validation fold.
    return {"val" + name.removeprefix("test"): v for name, v in metrics.items()}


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
        "--out", type=Path, default=None, help="default: runs/picai_f<fold>"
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
        default=8,
        choices=[1, 2, 4, 8],
        help=f"per GPU step; gradients accumulate to {BATCH_SIZE}, default: "
        "%(default)s",
    )
    parser.add_argument(
        "--workers", type=int, default=16, help="data loaders, default: %(default)s"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_DIR,
        help="the output of picai.prepare and nnU-Net, default: %(default)s",
    )
    args = parser.parse_args()

    n_train = len(PicaiVolumes(args.fold, "train", data_dir=args.data))
    out = args.out or Path("runs") / f"picai_f{args.fold}"
    metrics = run(
        args.fold,
        out,
        TrainConfig(
            epochs=budget_epochs(n_train, args.nnunet_epochs),
            batch_size=args.batch_size,
            num_workers=args.workers,
        ),
        data_dir=args.data,
    )
    (out / "val_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

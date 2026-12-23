"""Train and test mcDINO on ForestNet: the ForestNet column of the GEO-Bench
table (Sec. 5.3).

The model is the mcDINO recipe for 6 bands and 12 classes. The bands are
standardized with the statistics of GEO-Bench instead of being z-scored per
image.

The run keeps the checkpoint with the best accuracy of the EMA weights on the
validation split of GEO-Bench and reports its accuracy on the test split.

Usage, from ``experiments/``::

    python -m forestnet.run
"""

import argparse
import json
from pathlib import Path

from forestnet.scenes import BANDS, N_CLASSES, ForestNetScenes
from mcdino import default_config
from mcdino.config import McDINOConfig
from mcdino.train import McDINOModule, TrainConfig, evaluate, fit

BATCH_SIZE = 8  # per optimizer step
EPOCHS = 40
WARMUP_STEPS = 200


def model_config() -> McDINOConfig:
    """The recipe for 6 bands and 12 classes."""
    return default_config(
        channels=BANDS, spatial_dims=2, task="cls", num_classes=N_CLASSES
    )


def run(out_dir: Path, train: TrainConfig, devices: int) -> dict[str, float]:
    train = train.model_copy(
        update={
            "out_dir": str(out_dir),
            "zscore": False,  # standardized with the band statistics instead
            "monitor": "val_ema/cls/accuracy",
            "monitor_mode": "max",
        }
    )
    fit(
        model_config(),
        ForestNetScenes("train", augment=True),
        ForestNetScenes("valid"),
        train_config=train,
        accumulate_grad_batches=BATCH_SIZE // (train.batch_size * devices),
        devices=devices,
    )
    best = McDINOModule.load_from_checkpoint(out_dir / "best.ckpt")
    return evaluate(best, ForestNetScenes("test"), devices=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", type=Path, default=Path("runs/forestnet"), help="default: %(default)s"
    )
    parser.add_argument("--seed", type=int, default=0, help="default: %(default)s")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        choices=[1, 2, 4, 8],
        help=f"per GPU step; gradients accumulate to {BATCH_SIZE}, default: "
        "%(default)s",
    )
    parser.add_argument(
        "--devices", type=int, default=1, choices=[1, 2, 4], help="GPUs"
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="data loaders, default: %(default)s"
    )
    args = parser.parse_args()
    if BATCH_SIZE % (args.batch_size * args.devices):
        parser.error(f"batch size x devices must divide {BATCH_SIZE}")

    metrics = run(
        args.out,
        TrainConfig(
            epochs=EPOCHS,
            batch_size=args.batch_size,
            warmup_steps=WARMUP_STEPS,
            num_workers=args.workers,
            seed=args.seed,
        ),
        args.devices,
    )
    (args.out / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

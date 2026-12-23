"""Train one cell of Fig. 2b: a task, a channel count and a fusion depth.

The backbone is DINOv3 ViT-B/16 (L = 12). Fig. 2b compares the fusion depths
early ``k = 0``, mid ``k = L/2 = 6`` and late ``k = L = 12``. All other
settings are the mcDINO recipe, plus two auxiliary tasks (:func:`model_config`).

Usage, from ``experiments/``::

    python -m chess_study.run --task check --channels 12 --fusion-depth 6
"""

import argparse
import json
from pathlib import Path

from chess_study.boards import DATA_DIR, PIECE_SYMBOLS, TASKS, ChessBoards, mnist_glyphs
from mcdino.backbone import DINO_NUM_BLOCKS, DinoBackbone
from mcdino.config import ClsHead, Encoder, LoRA, McDINOConfig
from mcdino.train import McDINOModule, TrainConfig, evaluate, fit

BACKBONE: DinoBackbone = "dino_base"


def model_config(n_channels: int, k: int) -> McDINOConfig:
    """The label, plus two auxiliary tasks from the fused class token that ask
    it to hold the whole position: the piece on each square (cross-entropy) and
    the squares each side attacks (binary cross-entropy)."""
    # Early fusion with C != 3 has a new patch embedding, which must train.
    finetune = LoRA(train_patch_embed=k == 0 and n_channels != 3)
    return McDINOConfig(
        channels=[f"ch{i}" for i in range(n_channels)],
        encoder=Encoder(backbone=BACKBONE, fusion_depth=k, finetune=finetune),
        tasks={
            "cls": ClsHead(num_classes=2, depth_pooling="mean"),
            "piece_map": ClsHead(
                num_classes=len(PIECE_SYMBOLS) + 1,
                num_outputs=64,
                depth_pooling="mean",
                output_key="piece_logits",
            ),
            "attack_maps": ClsHead(
                num_classes=2 * 64, depth_pooling="mean", output_key="attack_logits"
            ),
        },
    )


def run(
    task: str,
    n_channels: int,
    k: int,
    out_dir: Path,
    train: TrainConfig,
) -> dict[str, float]:
    """Train on the train split, select by validation accuracy, and return the
    test metrics of the best checkpoint."""
    csv_path = DATA_DIR / f"{task}.csv.gz"
    glyphs = mnist_glyphs(DATA_DIR)

    def boards(split: str) -> ChessBoards:
        return ChessBoards(csv_path, split, n_channels, glyphs)

    train = train.model_copy(
        update={
            "out_dir": str(out_dir),
            "monitor": "val/cls/accuracy",
            "monitor_mode": "max",
        }
    )
    fit(
        model_config(n_channels, k),
        boards("train"),
        boards("val"),
        train_config=train,
    )
    best = McDINOModule.load_from_checkpoint(out_dir / "best.ckpt")
    return evaluate(best, boards("test"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--channels", type=int, required=True, choices=[3, 6, 8, 12])
    parser.add_argument(
        "--fusion-depth",
        type=int,
        required=True,
        choices=range(DINO_NUM_BLOCKS[BACKBONE] + 1),
        metavar="K",
        help="k: 0 early, 6 mid, 12 late fusion",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="default: runs/<task>_c<C>_k<K>"
    )
    parser.add_argument("--epochs", type=int, default=10, help="default: %(default)s")
    parser.add_argument(
        "--batch-size", type=int, default=256, help="default: %(default)s"
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="data loaders, default: %(default)s"
    )
    args = parser.parse_args()

    name = f"{args.task}_c{args.channels}_k{args.fusion_depth}"
    out = args.out or Path("runs") / name
    metrics = run(
        args.task,
        args.channels,
        args.fusion_depth,
        out,
        TrainConfig(
            epochs=args.epochs, batch_size=args.batch_size, num_workers=args.workers
        ),
    )
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

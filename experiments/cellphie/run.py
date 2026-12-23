"""Train and test mcDINO on CellPHIE: the CellPHIE column of the microscopy
table (Sec. 5.2).

The model is the mcDINO recipe for 14 channels and 20 classes (19 genes and
the control).

The metric of the benchmark is the AUROC of "this gene vs. the control", the
mean over the 19 genes (:func:`gene_vs_control_auroc`). The run keeps the
checkpoint with the best value of the EMA weights on the validation cells and
reports it on the test split.

Usage, from ``experiments/``::

    python -m cellphie.run
"""

import argparse
import json
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback
from torchmetrics import Metric
from torchmetrics.functional.classification import binary_auroc
from torchmetrics.utilities import dim_zero_cat

from cellphie.cells import GENES, N_CHANNELS, CellPHIECells
from mcdino import default_config
from mcdino.config import McDINOConfig
from mcdino.train import McDINOModule, TrainConfig, fit, predict

BATCH_SIZE = 32  # per optimizer step
EPOCHS = 15
WARMUP_STEPS = 200
MONITOR = "val_ema/cls/gene_auroc"


def model_config() -> McDINOConfig:
    """The recipe for 14 channels and 20 classes."""
    return default_config(
        channels=N_CHANNELS, spatial_dims=2, task="cls", num_classes=len(GENES)
    )


def gene_vs_control_auroc(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean over the genes of the AUROC of the score ``logit[gene] -
    logit[control]`` on the cells of the gene and the control cells (class 0).
    Genes without cells are left out."""
    control = labels == 0
    aurocs = []
    for gene in range(1, logits.shape[1]):
        cells = control | (labels == gene)
        is_gene = labels[cells] == gene
        if 0 < int(is_gene.sum()) < len(is_gene):
            score = logits[cells, gene] - logits[cells, 0]
            aurocs.append(binary_auroc(score.float(), is_gene.long()))
    return torch.stack(aurocs).mean() if aurocs else torch.tensor(float("nan"))


class GeneVsControlAUROC(Metric):
    """:func:`gene_vs_control_auroc` over all batches (and all GPUs)."""

    def __init__(self) -> None:
        super().__init__()
        self.add_state("logits", default=[], dist_reduce_fx="cat")
        self.add_state("labels", default=[], dist_reduce_fx="cat")

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        self.logits.append(logits.float())  # type: ignore[union-attr]
        self.labels.append(labels.long())  # type: ignore[union-attr]

    def compute(self) -> torch.Tensor:
        return gene_vs_control_auroc(
            dim_zero_cat(self.logits),  # type: ignore[arg-type]
            dim_zero_cat(self.labels),  # type: ignore[arg-type]
        )


class LogGeneAUROC(Callback):
    """Logs the metric of the EMA weights on the validation cells as
    ``MONITOR``, which selects ``best.ckpt``."""

    def __init__(self) -> None:
        self.metric = GeneVsControlAUROC()

    def on_validation_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        images, labels = batch
        with torch.no_grad():
            logits = pl_module(images, ema=True)["logits"]
        self.metric.to(pl_module.device).update(logits, labels)

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        pl_module.log(MONITOR, self.metric.compute())
        self.metric.reset()


def run(out_dir: Path, train: TrainConfig, devices: int) -> dict[str, float]:
    train = train.model_copy(
        update={"out_dir": str(out_dir), "monitor": MONITOR, "monitor_mode": "max"}
    )
    fit(
        model_config(),
        CellPHIECells("train", augment=True),
        CellPHIECells("val"),
        train_config=train,
        callbacks=[LogGeneAUROC()],
        accumulate_grad_batches=BATCH_SIZE // (train.batch_size * devices),
        devices=devices,
    )
    best = McDINOModule.load_from_checkpoint(out_dir / "best.ckpt")
    test = CellPHIECells("test")
    logits = predict(best, test, devices=1)["logits"]  # of the EMA weights
    labels = torch.tensor(test.labels)
    return {
        "test_ema/cls/gene_auroc": float(gene_vs_control_auroc(logits, labels)),
        "test_ema/cls/accuracy": float((logits.argmax(1) == labels).float().mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", type=Path, default=Path("runs/cellphie"), help="default: %(default)s"
    )
    parser.add_argument("--seed", type=int, default=0, help="default: %(default)s")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        choices=[1, 2, 4, 8, 16, 32],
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

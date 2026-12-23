"""Tests for the CellPHIE benchmark (``experiments/cellphie``)."""

import csv
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from cellphie import prepare
from cellphie import run as cellphie_run
from cellphie.cells import GENES, N_CHANNELS, SIZE, CellPHIECells, dihedral
from cellphie.run import GeneVsControlAUROC, gene_vs_control_auroc, model_config

from mcdino.train import TrainConfig


def _release(path, n_per_gene=10):
    """A small ``CELLPHIE.pkl``: ``n_per_gene`` cells of every gene on day 28,
    plus cells the benchmark leaves out (day 10, gene GAS7)."""
    rng = np.random.default_rng(0)
    rows = []
    for gene in [*GENES, "GAS7"]:
        for i in range(n_per_gene):
            mask = np.zeros((64, 64), bool)
            mask[16:48, 16:48] = True
            rows.append(
                {
                    "image": rng.integers(1, 256, (14, 64, 64), dtype=np.uint8),
                    "soma_mask": mask,
                    "Gene": gene,
                    "Time": "D10" if gene == "ARPC3" and i == 0 else "D28",
                    "train": int(i < n_per_gene - 2),
                }
            )
    df = pd.DataFrame(rows)
    df["Gene"] = df["Gene"].astype("category")
    df["Time"] = df["Time"].astype("category")
    with open(path, "wb") as f:
        pickle.dump(df, f)
    return df


class TestPrepare:
    def test_validation_cells_are_a_share_of_every_gene(self):
        genes = np.repeat(np.array(GENES), 20)
        is_train = np.tile(np.arange(20) < 15, len(GENES))
        val = prepare.validation_cells(genes, is_train)
        assert not (val & ~is_train).any()
        for gene in GENES:
            assert val[genes == gene].sum() == 2  # round(0.1 * 15)
        assert (prepare.validation_cells(genes, is_train) == val).all()  # fixed

    def test_main_writes_the_benchmark_cells(self, tmp_path):
        df = _release(tmp_path / "CELLPHIE.pkl")
        out = tmp_path / "data"
        prepare.prepare(tmp_path / "CELLPHIE.pkl", out)
        with open(out / "cells.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        kept = df[(df["Time"] == "D28") & (df["Gene"] != "GAS7")].reset_index()
        assert [r["gene"] for r in rows] == kept["Gene"].astype(str).tolist()
        split = [r["split"] for r in rows]
        assert split.count("test") == 2 * len(GENES)
        assert split.count("val") == len(GENES)  # round(0.1 * 8) = 1 per gene
        images = np.load(out / "images.npy")
        assert images.shape == (len(kept), 14, 64, 64) and images.dtype == np.uint8
        first = kept["image"][0] * kept["soma_mask"][0][None]
        assert (images[0] == first).all() and images[0, :, 0, 0].sum() == 0


@pytest.fixture
def data_dir(tmp_path):
    """Two cells per split, of the genes 0 and 3."""
    rng = np.random.default_rng(0)
    np.save(
        tmp_path / "images.npy", rng.integers(0, 256, (6, 14, 64, 64), dtype=np.uint8)
    )
    with open(tmp_path / "cells.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "gene", "split"])
        for i, split in enumerate(["train", "val", "test"] * 2):
            writer.writerow([i, GENES[0 if i < 3 else 3], split])
    return tmp_path


class TestCells:
    def test_items_of_a_split(self, data_dir):
        cells = CellPHIECells("test", data_dir=data_dir)
        assert cells.rows == [2, 5] and cells.labels == [0, 3]
        image, label = cells[1]
        assert image.shape == (N_CHANNELS, SIZE, SIZE) and label == 3
        assert image.dtype == torch.float32
        raw = torch.from_numpy(np.load(data_dir / "images.npy")[5]).float()
        assert torch.allclose(image.mean((1, 2)), raw.mean((1, 2)), rtol=0.01)
        with pytest.raises(ValueError, match="split"):
            CellPHIECells("valid", data_dir=data_dir)

    def test_dihedral_is_a_symmetry_of_the_square(self):
        image = torch.arange(2 * 4 * 4.0).reshape(2, 4, 4)
        torch.manual_seed(0)
        seen = {tuple(dihedral(image).flatten().tolist()) for _ in range(200)}
        assert len(seen) == 8
        for out in seen:
            assert sorted(out) == sorted(image.flatten().tolist())


class TestMetric:
    def test_gene_vs_control_auroc(self):
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3])
        logits = torch.zeros(7, 4)
        logits[:, 1] = torch.tensor([0, 1, 2, 3, 0, 0, 0.0])  # gene 1: AUROC 1
        logits[:, 2] = torch.tensor([1, 3, 0, 0, 0, 2, 0.0])  # gene 2: AUROC 0.25
        logits[:, 0] = 0.0
        logits[:, 3] = torch.tensor([0, 2, 0, 0, 0, 0, 1.0])  # gene 3: AUROC 0.5
        auroc = gene_vs_control_auroc(logits, labels)
        assert auroc == pytest.approx((1 + 0.25 + 0.5) / 3)
        # Relative to the control logit: shifting all logits of a cell changes
        # nothing.
        shifted = logits + torch.randn(7, 1)
        assert gene_vs_control_auroc(shifted, labels) == pytest.approx(float(auroc))

    def test_metric_over_batches(self):
        torch.manual_seed(0)
        logits, labels = torch.randn(40, 5), torch.arange(40) % 5
        metric = GeneVsControlAUROC()
        for i in range(0, 40, 16):
            metric.update(logits[i : i + 16], labels[i : i + 16])
        assert metric.compute() == pytest.approx(
            float(gene_vs_control_auroc(logits, labels))
        )


class TestRun:
    def test_model_config(self):
        cfg = model_config()
        assert cfg.encoder.backbone == "dino_large" and cfg.encoder.fusion_depth == 12
        assert not cfg.encoder.continuous_fusion and len(cfg.channels) == 14
        assert cfg.tasks["cls"].num_classes == 20

    def test_selects_on_validation_and_reports_on_test(self, tmp_path, monkeypatch):
        calls = {}

        def fit(config, train_set, val_set, train_config, callbacks, **kwargs):
            calls["fit"] = (train_config, callbacks, kwargs)

        logits = torch.randn(6, 20)

        class Test:
            labels = [0, 1, 0, 1, 2, 2]

        monkeypatch.setattr(cellphie_run, "CellPHIECells", lambda *a, **k: Test())
        monkeypatch.setattr(cellphie_run, "fit", fit)
        monkeypatch.setattr(
            cellphie_run, "predict", lambda module, data, **k: {"logits": logits}
        )
        monkeypatch.setattr(
            cellphie_run.McDINOModule, "load_from_checkpoint", lambda path: path
        )
        metrics = cellphie_run.run(tmp_path, TrainConfig(batch_size=8), devices=2)

        train, callbacks, kwargs = calls["fit"]
        assert (train.monitor, train.monitor_mode) == (cellphie_run.MONITOR, "max")
        assert isinstance(callbacks[0], cellphie_run.LogGeneAUROC)
        assert kwargs == {"accumulate_grad_batches": 2, "devices": 2}
        labels = torch.tensor(Test.labels)
        assert metrics["test_ema/cls/gene_auroc"] == pytest.approx(
            float(gene_vs_control_auroc(logits, labels))
        )

"""Tests for the ForestNet benchmark (``experiments/forestnet``)."""

import json

import h5py
import numpy as np
import pytest
import torch
from forestnet import prepare
from forestnet import run as forestnet_run
from forestnet.run import model_config
from forestnet.scenes import (
    BAND_MEAN,
    BAND_STD,
    BANDS,
    SIZE,
    ForestNetScenes,
    dihedral,
)

from mcdino.train import TrainConfig


def _release(source, n_scenes=6, size=32):
    """A small ``m-forestnet`` folder: ``n_scenes`` scenes, two per split."""
    source.mkdir()
    scenes = [f"scene_{i}" for i in range(n_scenes)]
    for i, scene in enumerate(scenes):
        with h5py.File(source / f"{scene}.hdf5", "w") as f:
            for b, band in enumerate(reversed(BANDS)):  # any order in the file
                data = np.full((size, size), 10 * i + 5 - b, np.uint8)
                f.create_dataset(f"{band}_2015-01-01", data=data)
    label_map = {"3": scenes[0::2], "7": scenes[1::2]}
    (source / "label_map.json").write_text(json.dumps(label_map))
    partition = {"train": scenes[:2], "valid": scenes[2:4], "test": scenes[4:]}
    (source / "default_partition.json").write_text(json.dumps(partition))
    stats = {b: {"mean": m, "std": s} for b, m, s in zip(BANDS, BAND_MEAN, BAND_STD)}
    (source / "band_stats.json").write_text(json.dumps(stats | {"label": {}}))


class TestPrepare:
    def test_reads_the_bands_in_order(self, tmp_path):
        _release(tmp_path / "src")
        bands = prepare.read_bands(tmp_path / "src" / "scene_1.hdf5")
        assert bands.shape == (6, 32, 32) and bands.dtype == np.uint8
        assert bands[:, 0, 0].tolist() == [10, 11, 12, 13, 14, 15]

    def test_writes_every_split(self, tmp_path):
        _release(tmp_path / "src")
        prepare.prepare(tmp_path / "src", tmp_path / "data")
        for split, first, label in (("train", 0, [3, 7]), ("test", 4, [3, 7])):
            images = np.load(tmp_path / "data" / f"{split}_images.npy")
            assert images.shape == (2, 6, 32, 32)
            assert images[0, 0, 0, 0] == 10 * first
            labels = np.load(tmp_path / "data" / f"{split}_labels.npy")
            assert labels.tolist() == label

    def test_checks_the_band_statistics(self, tmp_path):
        _release(tmp_path / "src")
        stats = json.loads((tmp_path / "src" / "band_stats.json").read_text())
        stats[BANDS[2]]["std"] = 1.0
        (tmp_path / "src" / "band_stats.json").write_text(json.dumps(stats))
        with pytest.raises(ValueError, match="band statistics"):
            prepare.prepare(tmp_path / "src", tmp_path / "data")


class TestScenes:
    def test_standardized_and_resized(self, tmp_path):
        _release(tmp_path / "src")
        prepare.prepare(tmp_path / "src", tmp_path / "data")
        scenes = ForestNetScenes("valid", data_dir=tmp_path / "data")
        assert len(scenes) == 2 and scenes.labels == [3, 7]
        image, label = scenes[1]
        assert image.shape == (6, SIZE, SIZE) and label == 7
        raw = torch.tensor([30.0 + b for b in range(6)])  # scene 3
        expected = (raw - torch.tensor(BAND_MEAN)) / torch.tensor(BAND_STD)
        assert torch.allclose(image[:, 100, 100], expected, atol=1e-5)
        with pytest.raises(ValueError, match="split"):
            ForestNetScenes("val", data_dir=tmp_path / "data")

    def test_dihedral_is_a_symmetry_of_the_square(self):
        image = torch.arange(2 * 4 * 4.0).reshape(2, 4, 4)
        torch.manual_seed(0)
        seen = {tuple(dihedral(image).flatten().tolist()) for _ in range(200)}
        assert len(seen) == 8


class TestRun:
    def test_model_config(self):
        cfg = model_config()
        assert cfg.encoder.backbone == "dino_large" and cfg.encoder.fusion_depth == 12
        assert not cfg.encoder.continuous_fusion and cfg.channels == BANDS
        assert cfg.tasks["cls"].num_classes == 12

    def test_selects_on_validation_and_reports_on_test(self, tmp_path, monkeypatch):
        calls = {}

        def fit(config, train_set, val_set, train_config, **kwargs):
            calls["fit"] = (train_config, kwargs)

        def evaluate(module, dataset, **kwargs):
            calls["evaluate"] = kwargs
            return {"test_ema/cls/accuracy": 0.6}

        monkeypatch.setattr(forestnet_run, "ForestNetScenes", lambda *a, **k: None)
        monkeypatch.setattr(forestnet_run, "fit", fit)
        monkeypatch.setattr(forestnet_run, "evaluate", evaluate)
        monkeypatch.setattr(
            forestnet_run.McDINOModule, "load_from_checkpoint", lambda path: path
        )
        metrics = forestnet_run.run(tmp_path, TrainConfig(batch_size=4), devices=1)

        train, kwargs = calls["fit"]
        assert (train.monitor, train.monitor_mode) == ("val_ema/cls/accuracy", "max")
        assert not train.zscore and train.out_dir == str(tmp_path)
        assert kwargs == {"accumulate_grad_batches": 2, "devices": 1}
        assert calls["evaluate"] == {"devices": 1}
        assert metrics == {"test_ema/cls/accuracy": 0.6}

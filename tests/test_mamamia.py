"""Tests for the MAMA-MIA experiment (``experiments/mamamia``)."""

import csv
import inspect
import json
import pickle
from types import SimpleNamespace

import blosc2
import lightning
import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch
from mamamia import evaluate as mamamia_evaluate
from mamamia import run as mamamia_run
from mamamia import volumes
from mamamia.augmentation import initial_window, nnunet_transforms
from mamamia.evaluate import MamaMiaEvaluation, dice, to_native, window_logits
from mamamia.prepare import (
    crop_box,
    dataset_json,
    folds_digest,
    make_folds,
    read_cases,
    splits,
)
from mamamia.volumes import MamaMiaPatches, fold_cases

from mcdino.train import TrainConfig

PATCH = (8, 32, 32)


def image_like(size, spacing, direction=(1, 0, 0, 0, 1, 0, 0, 0, 1)):
    image = sitk.Image(size, sitk.sitkInt16)
    image.SetSpacing(spacing)
    image.SetDirection(direction)
    return image


class TestPrepare:
    def test_axial_window_reaches_back_from_the_front_of_the_breast(self):
        # Identity direction (LPS): index axis 1 runs from anterior to posterior.
        image = image_like((400, 400, 120), (0.75, 0.75, 2.0))
        # The keys "z", "y", "x" of the release are index axes 0, 1, 2.
        box = {"z_min": 150, "z_max": 250, "y_min": 60, "y_max": 200}
        lo, hi = crop_box(image, box | {"x_min": 30, "x_max": 90})
        assert [b - a for a, b in zip(lo, hi)] == [256, 256, 80]  # 192 x 192 x 160 mm
        assert lo[1] == 60  # the anterior edge of the box
        assert (
            abs((lo[0] + hi[0]) / 2 - 200) <= 1 and abs((lo[2] + hi[2]) / 2 - 60) <= 1
        )

    def test_sagittal_window_is_centred(self):
        # The slice axis (index 2) runs left-right: a sagittal acquisition.
        image = image_like(
            (400, 400, 120), (0.75, 0.75, 2.0), (0, 0, 1, 1, 0, 0, 0, 1, 0)
        )
        box = {"z_min": 150, "z_max": 250, "y_min": 60, "y_max": 200}
        lo, hi = crop_box(image, box | {"x_min": 30, "x_max": 90})
        assert [b - a for a, b in zip(lo, hi)] == [256, 256, 80]
        for axis, centre in enumerate((200, 130, 60)):
            assert abs((lo[axis] + hi[axis]) / 2 - centre) <= 1

    def test_window_slides_inwards_and_keeps_short_axes(self):
        # 30 slices of 2 mm are fewer than the 80 of the window.
        image = image_like((300, 300, 30), (0.75, 0.75, 2.0))
        box = {"z_min": 0, "z_max": 40, "y_min": 250, "y_max": 300}
        lo, hi = crop_box(image, box | {"x_min": 0, "x_max": 30})
        assert (lo, hi) == ([0, 44, 0], [256, 300, 30])

    def test_folds(self):
        # 40 official test and 400 training cases of two sources, a quarter with pCR
        rng = np.random.default_rng(0)
        cases = [
            (f"{src}_{i:03d}", float(rng.random() < 0.25), i < 20)
            for src in ("DUKE", "ISPY2")
            for i in range(220)
        ]
        cases[25] = (cases[25][0], float("nan"), False)  # pCR missing: counts as 0
        folds = make_folds(cases)
        assert {c for c, f in folds.items() if f == 0} == {c for c, _, t in cases if t}
        assert [list(folds.values()).count(k) for k in range(5)] == [40] + [100] * 4
        for k in range(1, 5):
            # stratified: each training fold has a quarter of every source x pCR group
            for src in ("DUKE", "ISPY2"):
                group = [
                    c for c, p, t in cases if not t and c.startswith(src) and p == 1
                ]
                share = sum(folds[c] == k for c in group) / len(group)
                assert share == pytest.approx(0.25, abs=0.03)
        assert make_folds(cases) == folds  # seeded
        assert folds_digest(folds) != folds_digest({**folds, cases[0][0]: 1})
        for k, split in enumerate(splits(folds)):
            assert split["val"] == sorted(c for c, f in folds.items() if f == k)
            assert split["train"] == sorted(set(folds) - set(split["val"]))

    def test_read_cases(self, tmp_path):
        pytest.importorskip("openpyxl")
        (tmp_path / "train_test_splits.csv").write_text(
            "train_split,test_split\nDUKE_002,ISPY1_001\nNACT_003,\n"
        )
        clinical = {"patient_id": ["NACT_003", "ISPY1_001", "DUKE_002"]}
        clinical["pcr"] = [1.0, 0.0, float("nan")]
        pd.DataFrame(clinical).to_excel(
            tmp_path / "clinical_and_imaging_info.xlsx", sheet_name="dataset_info"
        )
        cases = read_cases(tmp_path)
        assert [(c, t) for c, _, t in cases] == [
            ("DUKE_002", False),
            ("ISPY1_001", True),
            ("NACT_003", False),
        ]
        assert np.isnan(cases[0][1]) and cases[2][1] == 1.0

    def test_dataset_json(self):
        js = dataset_json(1506)
        assert js["channel_names"] == {
            "0": "DCE-pre",
            "1": "DCE-post1",
            "2": "DCE-post2",
        }
        assert (
            js["labels"] == {"background": 0, "tumour": 1} and js["numTraining"] == 1506
        )


@pytest.fixture
def preprocessed(tmp_path):
    """Two cases in the layout of nnU-Net's preprocessed data; case_1 has one
    tumour voxel."""
    folder = tmp_path / "nnUNetPlans_3d_fullres"
    folder.mkdir()
    config = {"data_identifier": folder.name, "patch_size": list(PATCH)}
    plans = {"configurations": {"3d_fullres": config}}
    (tmp_path / "nnUNetPlans.json").write_text(json.dumps(plans))
    splits_ = [{"train": ["case_1"], "val": ["case_0"]}]
    (tmp_path / "splits_final.json").write_text(json.dumps(splits_))
    rng = np.random.default_rng(0)
    for i in range(2):
        image = rng.standard_normal((3, 20, 80, 80)).astype(np.float32)
        seg = np.zeros((1, 20, 80, 80), np.int8)
        locations = {1: np.zeros((0, 4), np.int64)}
        if i == 1:
            seg[0, 10, 60, 20] = 1
            locations = {1: np.array([[0, 10, 60, 20]])}
        blosc2.asarray(image, urlpath=str(folder / f"case_{i}.b2nd"), mode="w")
        blosc2.asarray(seg, urlpath=str(folder / f"case_{i}_seg.b2nd"), mode="w")
        with open(folder / f"case_{i}.pkl", "wb") as f:
            pickle.dump({"class_locations": locations}, f)
    return tmp_path


class TestVolumes:
    def test_fold_cases(self, preprocessed):
        assert fold_cases(preprocessed, 0, "train") == ["case_1"]
        assert fold_cases(preprocessed, 0, "val") == ["case_0"]

    def test_patch_shapes(self, preprocessed):
        torch.manual_seed(0)
        patches = MamaMiaPatches(preprocessed, 0, PATCH)
        assert len(patches) == 1
        x, y = patches[0]
        assert x.shape == (3, *PATCH) and x.dtype == torch.float32
        assert y.shape == PATCH and y.dtype == torch.long
        assert set(y.unique().tolist()) <= {0, 1}

    def test_a_third_of_the_patches_are_centred_on_the_tumour(self, preprocessed):
        patches = MamaMiaPatches(preprocessed, 0, PATCH)
        shape = (20, 80, 80)
        # The window (8, 37, 37) of a tumour patch centred on the voxel (10, 60, 20)
        centred = [6, 42, 2]
        rng = np.random.default_rng(0)
        corners = [patches._lower_corner(shape, "case_1", rng) for _ in range(600)]
        assert 0.28 < np.mean([c == centred for c in corners]) < 0.38

    def test_patches_are_anywhere_without_tumour(self, preprocessed, monkeypatch):
        monkeypatch.setattr(volumes, "FOREGROUND_FRACTION", 1.0)
        patches = MamaMiaPatches(preprocessed, 0, PATCH)
        rng = np.random.default_rng(0)
        corners = {
            tuple(patches._lower_corner((20, 80, 80), "case_0", rng)) for _ in range(20)
        }
        assert len(corners) > 1


class TestAugmentation:
    def test_window_of_the_plan_patch(self):
        # Dummy 2D: the patch's own depth; in-plane 192 / 0.85.
        assert initial_window((56, 192, 192)) == (56, 225, 225)

    def test_keeps_the_shape(self):
        torch.manual_seed(0)
        window = initial_window(PATCH)
        image = torch.randn(3, *window)
        seg = torch.full((1, *window), -1, dtype=torch.int16)
        seg[:, 2:6, 10:20, 10:20] = 1
        out = nnunet_transforms(PATCH)(image=image, segmentation=seg)
        assert out["image"].shape == (3, *PATCH) and torch.isfinite(out["image"]).all()
        assert out["segmentation"].shape == (1, *PATCH)
        assert set(out["segmentation"].unique().tolist()) <= {0, 1}

    def test_is_that_of_nnunet(self):
        # Runs only where nnU-Net is installed, which CI does not do.
        nnunet = pytest.importorskip("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
        from nnunetv2.training.data_augmentation.compute_initial_patch_size import (
            get_patch_size,
        )

        patch = (56, 192, 192)
        rotation = (-np.pi, np.pi)
        reference = nnunet.nnUNetTrainer.get_training_transforms(
            patch_size=patch,
            rotation_for_DA=rotation,
            deep_supervision_scales=None,
            mirror_axes=(0, 1, 2),
            do_dummy_2d_data_aug=True,
            use_mask_for_norm=[False] * 3,
        ).transforms

        def settings(transform):
            return repr(vars(transform))

        ours = nnunet_transforms(patch).transforms
        assert [settings(t) for t in ours] == [settings(t) for t in reference]
        window = list(get_patch_size(patch, rotation, rotation, rotation, (0.85, 1.25)))
        window[0] = patch[0]  # nnU-Net's rule for dummy 2D augmentation
        assert initial_window(patch) == tuple(window)


class _Voxelwise(torch.nn.Module):
    """A stand-in for the network: per-voxel logits (x0, -x0)."""

    device = torch.device("cpu")

    def forward(self, x, ema=False):
        return {"mask_segmentation": torch.cat([x[:, :1], -x[:, :1]], dim=1)}


class TestEvaluate:
    def test_sliding_window_returns_the_logits_of_every_voxel(self):
        # Overlapping windows on two axes, padding on the first (6 < 8).
        image = np.random.default_rng(0).normal(size=(3, 6, 20, 30)).astype(np.float32)
        logits = window_logits(_Voxelwise(), image, (8, 16, 16), ema=True)
        assert logits.shape == (2, 6, 20, 30)
        np.testing.assert_allclose(logits[0], image[0], atol=1e-5)
        np.testing.assert_allclose(logits[1], -image[0], atol=1e-5)

    def test_dice_is_zero_when_both_masks_are_empty(self):
        empty = np.zeros((4, 4, 4), np.uint8)
        assert dice(empty, empty) == 0.0
        mask = empty.copy()
        mask[:2] = 1
        assert dice(mask, mask) == 1.0 and dice(mask, empty) == 0.0
        half = empty.copy()
        half[:1] = 1
        assert dice(mask, half) == pytest.approx(2 / 3)

    def test_to_native_round_trip(self):
        # Runs only where nnU-Net is installed, which CI does not do.
        pytest.importorskip("nnunetv2")
        # The native case: (10, 40, 40) at 2 x 0.7 x 0.7 mm, cropped by nnU-Net
        # from (12, 50, 44); preprocessed at 2 x 1.4 x 1.4 mm, (10, 20, 20).
        native = np.zeros((12, 50, 44), np.uint8)
        native[3:9, 15:35, 12:32] = 1
        bbox = [[1, 11], [5, 45], [2, 42]]
        labels = np.zeros((10, 20, 20), np.int64)
        labels[2:8, 5:15, 5:15] = 1
        logits = np.stack([1 - labels, labels]).astype(np.float32)
        properties = {
            "shape_after_cropping_and_before_resampling": (10, 40, 40),
            "spacing": [2.0, 0.7, 0.7],
            "shape_before_cropping": native.shape,
            "bbox_used_for_cropping": bbox,
        }
        kwargs = {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None}
        config = {
            "spacing": [2.0, 1.4, 1.4],
            "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
            "resampling_fn_probabilities_kwargs": kwargs,
        }
        plan = {
            "configurations": {"3d_fullres": config},
            "transpose_forward": [0, 1, 2],
        }
        pred = to_native(logits, properties, plan)
        assert pred.shape == native.shape and pred.dtype == np.uint8
        assert dice(pred, native) > 0.95

    def test_evaluation_of_an_epoch(self, tmp_path, monkeypatch):
        # The path of the reported scores, end to end: sliding window, export to
        # the native grid in spawned workers, Dice against the ground truth files.
        # Runs only where nnU-Net is installed, which CI does not do.
        pytest.importorskip("nnunetv2")
        monkeypatch.setattr(mamamia_evaluate, "WORKERS", 2)
        pre = tmp_path / "pre"
        folder = pre / "nnUNetPlans_3d_fullres"
        (pre / "gt_segmentations").mkdir(parents=True)
        folder.mkdir()
        kwargs = {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None}
        config = {
            "data_identifier": folder.name,
            "patch_size": [4, 16, 16],
            "spacing": [2.0, 0.7, 0.7],
            "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
            "resampling_fn_probabilities_kwargs": kwargs,
        }
        plans = {
            "configurations": {"3d_fullres": config},
            "transpose_forward": [0, 1, 2],
        }
        (pre / "nnUNetPlans.json").write_text(json.dumps(plans))
        cases = ["case_0", "case_1"]
        (pre / "splits_final.json").write_text(
            json.dumps([{"train": [], "val": cases}])
        )
        rng = np.random.default_rng(0)
        for case in cases:
            # (6, 20, 24) voxels, cropped by nnU-Net from (8, 24, 30)
            image = rng.standard_normal((3, 6, 20, 24)).astype(np.float32)
            blosc2.asarray(image, urlpath=str(folder / f"{case}.b2nd"), mode="w")
            bbox = [[1, 7], [2, 22], [3, 27]]
            properties = {
                "spacing": [2.0, 0.7, 0.7],
                "shape_after_cropping_and_before_resampling": (6, 20, 24),
                "shape_before_cropping": (8, 24, 30),
                "bbox_used_for_cropping": bbox,
            }
            with open(folder / f"{case}.pkl", "wb") as f:
                pickle.dump(properties, f)
            # _Voxelwise predicts the tumour where the first channel is negative
            gt = np.zeros((8, 24, 30), np.uint8)
            gt[1:7, 2:22, 3:27] = image[0] < 0
            sitk.WriteImage(
                sitk.GetImageFromArray(gt),
                str(pre / "gt_segmentations" / f"{case}.nii.gz"),
            )
        out = tmp_path / "out"
        evaluation = MamaMiaEvaluation(pre, 0, out, (4, 16, 16), {1, 2})
        trainer = SimpleNamespace(current_epoch=0, global_step=3)
        evaluation.on_train_epoch_end(trainer, _Voxelwise())
        (row,) = evaluation.history()
        assert (row["epoch"], row["step"]) == (1, 3)
        assert row["main"] == pytest.approx(1.0) and row["ema"] == pytest.approx(1.0)
        with open(out / "cases" / "ema_ep0001.csv") as f:
            assert [r["case"] for r in csv.DictReader(f)] == cases


class TestRun:
    def test_model_config(self):
        cfg = mamamia_run.model_config()
        assert cfg.encoder.backbone == "dino_large" and cfg.encoder.fusion_depth == 12
        assert cfg.channels == ["DCE-pre", "DCE-post1", "DCE-post2"]
        head = cfg.tasks["seg"]
        assert head.output_key == "mask_segmentation" and head.num_classes == 2

    def test_budget_and_evaluations_of_fold_1(self):
        # 1,000 nnU-Net epochs of 500 patches over 1,206 training cases.
        epochs = mamamia_run.budget_epochs(1206)
        assert epochs == 415
        assert sorted(mamamia_run.eval_epochs(epochs, 20)) == [
            21, 42, 62, 83, 104, 124, 145, 166, 187, 208,
            228, 249, 270, 290, 311, 332, 353, 374, 394, 415,
        ]  # fmt: skip

    def test_wiring(self, tmp_path, monkeypatch):
        calls = {}

        class Evaluation:
            def __init__(self, preprocessed, fold, out_dir, patch, epochs):
                calls["evaluation"] = (fold, out_dir, patch, epochs)

            def history(self):
                return [{"epoch": 4, "main": 0.4, "ema": 0.5}]

        def fit(config, train_set, val_set, train_config, **kwargs):
            calls["fit"] = (train_set, val_set, train_config, kwargs)

        monkeypatch.setattr(mamamia_run, "MamaMiaEvaluation", Evaluation)
        monkeypatch.setattr(mamamia_run, "MamaMiaPatches", lambda *a: a)
        monkeypatch.setattr(mamamia_run, "fit", fit)
        train = TrainConfig(epochs=4, batch_size=2, grad_clip=12.0)
        history = mamamia_run.run(tmp_path / "pre", 1, tmp_path, PATCH, train, 2)

        train_set, val_set, train, kwargs = calls["fit"]
        assert train_set == (tmp_path / "pre", 1, PATCH) and val_set is None
        assert not train.zscore and train.grad_clip == 12.0
        assert train.out_dir == str(tmp_path)
        assert len(kwargs.pop("callbacks")) == 1
        assert kwargs == {"accumulate_grad_batches": 4, "devices": 1}
        inspect.signature(lightning.Trainer).bind(**kwargs)  # what fit passes on
        assert calls["evaluation"] == (1, tmp_path, PATCH, {2, 4})
        assert history == [{"epoch": 4, "main": 0.4, "ema": 0.5}]

    @pytest.mark.parametrize("left_over", ["val_metrics.jsonl", "last.ckpt"])
    def test_refuses_the_folder_of_an_earlier_run(self, tmp_path, left_over):
        # last.ckpt alone: a run interrupted before its first evaluation
        (tmp_path / left_over).write_text("{}\n")
        with pytest.raises(FileExistsError):
            mamamia_run.run(tmp_path, 1, tmp_path, PATCH, TrainConfig(epochs=4), 2)

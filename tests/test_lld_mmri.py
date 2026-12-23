"""Tests for the LLD-MMRI study of Sec. 3 (``experiments/lld_mmri``)."""

import csv
import json

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from batchgeneratorsv2.transforms.intensity.brightness import (
    MultiplicativeBrightnessTransform,
)
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform
from lld_mmri import run as lld_run
from lld_mmri.augmentation import nnunet_transforms
from lld_mmri.prepare import crop_phase, find_cases, stratified_folds
from lld_mmri.run import model_config
from lld_mmri.volumes import PHASES, SIZE, LLDVolumes

from mcdino.train import TrainConfig


class TestPrepare:
    @pytest.mark.parametrize(
        "direction,origin",
        [
            ((1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0)),
            ((-1, 0, 0, 0, -1, 0, 0, 0, 1), (50, -20, 7)),
        ],
        ids=["identity", "rotated"],
    )
    def test_crop_is_centred_on_the_lesion_at_a_fixed_scale(
        self, tmp_path, direction, origin
    ):
        image = np.zeros((20, 100, 100), np.uint8)  # (z, y, x), 1 x 1 x 5 mm
        image[8:12, 40:60, 30:50] = 200  # a lesion of 20 x 20 x 20 mm
        itk = sitk.GetImageFromArray(image)
        itk.SetSpacing((1.0, 1.0, 5.0))
        itk.SetDirection(direction)
        itk.SetOrigin(origin)
        sitk.WriteImage(itk, str(tmp_path / "phase.nii.gz"))
        box = {"x_min": 30, "x_max": 49, "y_min": 40, "y_max": 59}
        roi = crop_phase(tmp_path / "phase.nii.gz", box | {"z_min": 8, "z_max": 11})
        assert roi.shape == (32, 224, 224) and roi.dtype == np.uint8
        assert roi[16, 112, 112] == 200 and roi[0, 0, 0] == 0
        # 20 mm at 128 / 224 mm per voxel
        assert abs(int((roi[16, 112] > 100).sum()) - 35) <= 1

    def test_finds_the_patients_with_all_phases(self, tmp_path):
        (tmp_path / "images").mkdir()
        box = {f"{a}_{m}": 1.0 for a in "xyz" for m in ("min", "max")}
        annotation: dict = {"Annotation_info": {}}
        for patient, phases in (
            ("MR-2", PHASES),
            ("MR-1", PHASES),
            ("MR-3", PHASES[:7]),
        ):
            for phase in phases:
                (tmp_path / "images" / f"{patient}_1_{phase}_0000.nii.gz").touch()
            annotation["Annotation_info"][patient] = [
                {
                    # The annotation spells "In Phase", the file names "InPhase".
                    "phase": phase.replace("Phase", " Phase"),
                    "annotation": {
                        "lesion": {"0": {"category": 3, "bbox": {"3D_box": box}}}
                    },
                }
                for phase in PHASES
            ]
        (tmp_path / "LLD_MMRI_Annotation.json").write_text(json.dumps(annotation))
        cases = find_cases(tmp_path)
        assert [(case.patient, case.label) for case in cases] == [
            ("MR1", 3),
            ("MR2", 3),
        ]
        assert set(cases[0].files) == set(cases[0].boxes) == set(PHASES)

    def test_folds_are_stratified_and_fixed(self):
        labels = [0] * 10 + [1] * 5
        folds = stratified_folds(labels)
        assert folds == [2, 2, 3, 3, 0, 4, 1, 4, 1, 0, 0, 3, 1, 2, 4]
        for k in range(5):
            assert [labels[i] for i in range(15) if folds[i] == k] == [0, 0, 1]


@pytest.fixture
def data_dir(tmp_path):
    """Five random cases, one per fold."""
    (tmp_path / "volumes").mkdir()
    rng = np.random.default_rng(0)
    with open(tmp_path / "cases.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "label", "fold"])
        for i in range(5):
            volume = rng.integers(0, 256, (8, 4, 16, 16), dtype=np.uint8)
            np.save(tmp_path / "volumes" / f"LLD_{i:04d}.npy", volume)
            writer.writerow([f"LLD_{i:04d}", i, i])
    return tmp_path


class TestVolumes:
    def test_a_fold_is_the_validation_set(self, data_dir):
        assert LLDVolumes(2, "val", data_dir=data_dir).labels == [2]
        assert LLDVolumes(2, "train", data_dir=data_dir).labels == [0, 1, 3, 4]
        with pytest.raises(ValueError, match="split"):
            LLDVolumes(2, "test", data_dir=data_dir)

    def test_every_phase_is_z_scored(self, data_dir):
        volume, label = LLDVolumes(0, "val", data_dir=data_dir)[0]
        assert volume.shape == (8, 4, 16, 16) and label == 0
        assert torch.allclose(volume.mean((1, 2, 3)), torch.zeros(8), atol=1e-5)
        assert torch.allclose(volume.std((1, 2, 3)), torch.ones(8), atol=1e-5)


class TestAugmentation:
    def test_keeps_the_shape(self):
        torch.manual_seed(0)
        volume = torch.randn(8, 32, SIZE, SIZE)
        out = nnunet_transforms(SIZE)(image=volume)["image"]
        assert out.shape == (8, 32, SIZE, SIZE) and torch.isfinite(out).all()

    def test_is_that_of_nnunet_without_brightness_and_contrast(self):
        # Runs only where nnU-Net is installed, which CI does not do.
        nnunet = pytest.importorskip("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")
        reference = nnunet.nnUNetTrainer.get_training_transforms(
            patch_size=(32, SIZE, SIZE),
            rotation_for_DA=(-np.pi, np.pi),
            deep_supervision_scales=None,
            mirror_axes=(0, 1, 2),
            do_dummy_2d_data_aug=True,
        ).transforms[:-1]  # the last one removes a segmentation label
        removed = (MultiplicativeBrightnessTransform, ContrastTransform)
        reference = [
            t for t in reference if not isinstance(getattr(t, "transform", t), removed)
        ]

        def settings(transform):  # without those for segmentation masks
            return repr({k: v for k, v in vars(transform).items() if "seg" not in k})

        ours = nnunet_transforms(SIZE).transforms
        assert [settings(t) for t in ours] == [settings(t) for t in reference]


class TestRun:
    def test_model_config(self):
        for k in (0, 12, 24):
            cfg = model_config(k)
            assert cfg.encoder.fusion_depth == k
            assert cfg.encoder.finetune.train_patch_embed == (k == 0)
        cfg = model_config(12)
        assert cfg.encoder.backbone == "dino_large" and cfg.channels == PHASES
        head = cfg.tasks["cls"]
        assert head.num_classes == 7 and head.depth_pooling == "attention"

    def test_selects_and_reports_on_the_validation_fold(self, tmp_path, monkeypatch):
        calls = {}

        def fit(config, train_set, val_set, train_config, **kwargs):
            calls["fit"] = (config, train_config, kwargs)

        def evaluate(module, dataset, **kwargs):
            calls["evaluate"] = kwargs
            return {"test/loss": 1.0, "test_ema/cls/f1": 0.5}

        monkeypatch.setattr(lld_run, "LLDVolumes", lambda *a, **k: None)
        monkeypatch.setattr(lld_run, "fit", fit)
        monkeypatch.setattr(lld_run, "evaluate", evaluate)
        monkeypatch.setattr(
            lld_run.McDINOModule, "load_from_checkpoint", lambda path: path
        )
        metrics = lld_run.run(12, 0, tmp_path, TrainConfig(batch_size=2))

        config, train, kwargs = calls["fit"]
        assert config.encoder.fusion_depth == 12
        assert (train.monitor, train.monitor_mode) == ("val_ema/cls/f1", "max")
        assert train.out_dir == str(tmp_path)
        assert kwargs == {"accumulate_grad_batches": 4, "devices": 1}
        assert calls["evaluate"] == {"devices": 1}
        assert metrics == {"val/loss": 1.0, "val_ema/cls/f1": 0.5}

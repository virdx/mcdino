"""Tests for the PI-CAI experiment (``experiments/picai``)."""

import csv
import inspect
import json

import blosc2
import lightning
import numpy as np
import pytest
import SimpleITK as sitk
import torch
from lightning.pytorch.loggers import CSVLogger
from picai import prepare
from picai import run as picai_run
from picai.prepare import dataset_json, prepare_case, read_cases
from picai.volumes import CROP, DATASET, PLANS, PicaiVolumes, centre_crop

from mcdino import default_config
from mcdino.train import McDINOModule, TrainConfig, evaluate, zscore_per_channel


def write_split(tmp_path, cases, positives):
    """``splits.json`` with case ``i`` validated in fold ``i % 5``, and a
    marksheet in which the cases in ``positives`` have csPCa."""
    splits = [
        {
            "train": sorted(c for i, c in enumerate(cases) if i % 5 != k),
            "val": sorted(c for i, c in enumerate(cases) if i % 5 == k),
        }
        for k in range(5)
    ]
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    with open(tmp_path / "marksheet.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_id", "study_id", "case_ISUP", "case_csPCa"])
        for c in cases:
            positive = c in positives
            writer.writerow(
                [*c.split("_"), 2 if positive else 0, "YES" if positive else "NO"]
            )
    return tmp_path / "splits.json", tmp_path / "marksheet.csv"


def image(size, spacing, value=0.0, pixel=sitk.sitkFloat32):
    out = sitk.Image(size, pixel) + value
    out.SetSpacing(spacing)
    out.SetOrigin((-10.0, -10.0, 0.0))
    return out


class TestPrepare:
    CASES = [f"{10000 + i}_{1000000 + i}" for i in range(1500)]

    def test_reads_the_official_split(self, tmp_path):
        splits, marksheet = write_split(tmp_path, self.CASES, set(self.CASES[:425]))
        rows = read_cases(splits, marksheet)
        assert [r["case"] for r in rows] == self.CASES
        assert sum(r["csPCa"] for r in rows) == 425
        assert [r["fold"] for r in rows[:6]] == [0, 1, 2, 3, 4, 0]

    def test_refuses_the_picai_nnunet_split(self, tmp_path):
        # splits/picai_nnunet: all negatives, but only 220 of the 425 positives.
        cases = self.CASES[205:]
        splits, marksheet = write_split(tmp_path, cases, set(cases[:220]))
        with pytest.raises(ValueError, match="official"):
            read_cases(splits, marksheet)

    def test_refuses_a_case_in_two_validation_folds(self, tmp_path):
        splits, marksheet = write_split(tmp_path, self.CASES, set(self.CASES[:425]))
        folds = json.loads(splits.read_text())
        folds[1]["val"].append(self.CASES[0])
        splits.write_text(json.dumps(folds))
        with pytest.raises(ValueError, match="folds 0 and 1"):
            read_cases(splits, marksheet)

    @pytest.fixture
    def release(self, tmp_path, monkeypatch):
        """Two cases of the release: the DWI and ADC on a coarser grid than the
        T2W image; case 10001_1000001 has a binary delineation (Pooch25) on the
        DWI grid, case 10000_1000000 an empty ISUP-graded one (resampled)."""
        monkeypatch.setattr(prepare, "RAW", tmp_path / "raw")
        for folder in ("imagesTr", "labelsTr"):
            (tmp_path / "raw" / folder).mkdir(parents=True)
        human_expert = tmp_path / "labels/csPCa_lesion_delineations/human_expert"
        for i, folder in enumerate(prepare.DELINEATIONS):
            case = f"1000{i}_100000{i}"
            (tmp_path / "images" / case[:5]).mkdir(parents=True)
            t2w = image((40, 40, 6), (0.5, 0.5, 3.0), pixel=sitk.sitkInt16)
            sitk.WriteImage(
                t2w, str(tmp_path / "images" / case[:5] / f"{case}_t2w.mha")
            )
            for value, sequence in enumerate(("adc", "hbv"), start=7):
                dwi = image((10, 10, 6), (2.0, 2.0, 3.0), float(value), sitk.sitkInt16)
                path = tmp_path / "images" / case[:5] / f"{case}_{sequence}.mha"
                sitk.WriteImage(dwi, str(path))
            if folder == "resampled":
                mask = image((40, 40, 6), (0.5, 0.5, 3.0), pixel=sitk.sitkUInt8)
            else:
                lesion = np.zeros((6, 10, 10), np.uint8)
                lesion[3, 2:4, 2:4] = 1
                mask = sitk.GetImageFromArray(lesion)
                mask.CopyInformation(dwi)
            (human_expert / folder).mkdir(parents=True)
            sitk.WriteImage(mask, str(human_expert / folder / f"{case}.nii.gz"))
        return tmp_path

    def test_puts_every_sequence_and_the_mask_on_the_t2w_grid(self, release):
        assert prepare_case(release / "images", release / "labels", "10001_1000001")
        raw = release / "raw"
        t2w = sitk.ReadImage(str(raw / "imagesTr/10001_1000001_0000.nii.gz"))
        assert t2w.GetPixelID() == sitk.sitkInt16  # as released
        for i, value in ((1, 7.0), (2, 8.0)):
            out = sitk.ReadImage(str(raw / f"imagesTr/10001_1000001_000{i}.nii.gz"))
            assert out.GetSize() == (40, 40, 6) and out.GetSpacing() == t2w.GetSpacing()
            assert out.GetPixelID() == sitk.sitkFloat32
            # linear interpolation of a constant, inside the DWI field of view
            assert sitk.GetArrayViewFromImage(out)[:, 4:32, 4:32].min() == value
        mask = sitk.ReadImage(str(raw / "labelsTr/10001_1000001.nii.gz"))
        array = sitk.GetArrayFromImage(mask)
        assert mask.GetSize() == (40, 40, 6) and set(np.unique(array)) == {0, 1}
        # a 4 x 4 mm lesion of the 2 mm grid is 8 x 8 voxels of the 0.5 mm grid
        assert array.sum() == 64 and array[3].sum() == 64

    def test_reports_an_empty_mask(self, release):
        assert not prepare_case(release / "images", release / "labels", "10000_1000000")

    def test_dataset_json(self):
        js = dataset_json(1500)
        assert js["channel_names"] == {"0": "T2W", "1": "ADC", "2": "DWI"}
        assert js["labels"] == {"background": 0, "csPCa": 1}
        assert js["numTraining"] == 1500


@pytest.fixture
def data_dir(tmp_path):
    """Ten cases, two per fold, in the layout of nnU-Net's preprocessed data:
    eight slices of 64 x 64, so that the crop pads them; case ``i`` has the
    value ``i`` at the centre of its T2W image, and csPCa when ``i`` is odd."""
    folder = tmp_path / "nnUNet_preprocessed" / DATASET / f"{PLANS}_3d_fullres"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(10):
        case = f"case_{i}"
        volume = rng.standard_normal((3, 8, 64, 64)).astype(np.float32)
        volume[0, 4, 32, 32] = i
        blosc2.asarray(volume, urlpath=str(folder / f"{case}.b2nd"), mode="w")
        rows.append({"case": case, "csPCa": i % 2, "fold": i // 2})
    with open(tmp_path / "cases.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "csPCa", "fold"])
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path


class TestVolumes:
    def test_centre_crop(self):
        image = np.arange(2 * 5 * 6 * 7, dtype=np.float32).reshape(2, 5, 6, 7)
        out = centre_crop(image, (3, 6, 9))
        # cropped by one slice on each side, as is in y, padded by one in x
        np.testing.assert_array_equal(out[:, :, :, 1:8], image[:, 1:4])
        assert not out[:, :, :, 0].any() and not out[:, :, :, 8].any()

    def test_a_fold_is_the_validation_set(self, data_dir):
        val = PicaiVolumes(1, "val", data_dir=data_dir)
        train = PicaiVolumes(1, "train", data_dir=data_dir)
        assert val.cases == ["case_2", "case_3"] and val.labels == [0, 1]
        assert len(train) == 8 and not set(train.cases) & set(val.cases)
        with pytest.raises(ValueError):
            PicaiVolumes(1, "test", data_dir=data_dir)

    def test_the_crop_is_centred(self, data_dir):
        volume, label = PicaiVolumes(1, "val", data_dir=data_dir)[1]
        assert volume.shape == (3, *CROP) and volume.dtype == torch.float32
        assert label == 1
        # (8, 64, 64) is padded by (8, 96, 96) voxels before its first
        assert volume[0, 12, 128, 128] == 3
        assert volume[:, 8:16, 96:160, 96:160].abs().min() > 0
        volume[:, 8:16, 96:160, 96:160] = 0
        assert not volume.any()

    def test_augmentation_keeps_the_shape(self, data_dir):
        torch.manual_seed(0)
        volume, _ = PicaiVolumes(1, "train", augment=True, data_dir=data_dir)[0]
        assert volume.shape == (3, *CROP) and torch.isfinite(volume).all()


class _Stub(torch.nn.Module):
    """A stand-in for the network: the score of csPCa is the voxel at the
    centre of the crop's T2W channel, or its negative."""

    def __init__(self, sign: float) -> None:
        super().__init__()
        self.sign = sign

    def forward(self, image, region_mask=None):
        score = self.sign * image[:, 0, 12, 128, 128]
        return {"logits": torch.stack([torch.zeros_like(score), score], dim=1)}


def auroc(scores, labels):
    """The probability that a positive case scores above a negative one."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    pairs = [(p > n) + 0.5 * (p == n) for p in pos for n in neg]
    return sum(pairs) / len(pairs)


class TestEvaluation:
    def test_auroc_of_the_cases(self, data_dir):
        # Cases 0 to 7 (without augmentation), 4 with csPCa; their scores are
        # the centre voxels after the z-score of the model.
        cases = PicaiVolumes(4, "train", data_dir=data_dir)
        scores = [
            float(zscore_per_channel(x[None])[0, 0, 12, 128, 128]) for x, _ in cases
        ]
        assert np.argsort(scores).tolist() == list(range(8))
        # A small backbone; the network is replaced by the stub.
        config = default_config(
            channels=3, spatial_dims=3, task="cls", num_classes=2, turbo=True
        )
        train = TrainConfig(batch_size=3, num_workers=0, precision="32-true")
        module = McDINOModule(model=config.model_dump(), train=train.model_dump())
        module.model, module.ema_model = _Stub(1.0), _Stub(-1.0)
        metrics = evaluate(
            module, cases, accelerator="cpu", devices=1, enable_progress_bar=False
        )
        expected = auroc(scores, cases.labels)  # 10 of 16 pairs in order
        assert expected == 0.625
        assert metrics["test/cls/auroc"] == pytest.approx(expected)
        assert metrics["test_ema/cls/auroc"] == pytest.approx(1 - expected)


class TestRun:
    def test_model_config(self):
        cfg = picai_run.model_config()
        assert cfg.encoder.backbone == "dino_large" and cfg.encoder.fusion_depth == 12
        assert cfg.channels == ["T2W", "ADC", "DWI"]
        head = cfg.tasks["cls"]
        assert head.num_classes == 2 and head.depth_pooling == "attention"

    def test_budget_of_the_folds(self):
        # 1,000 nnU-Net epochs of 500 patches; folds 0 and 1 train on 1,200
        # and 1,202 cases.
        assert picai_run.budget_epochs(1200) == 417
        assert picai_run.budget_epochs(1202) == 416

    def test_wiring(self, tmp_path, monkeypatch):
        calls = {}

        class Volumes:
            def __init__(self, fold, split, augment=False, data_dir=None):
                calls.setdefault("volumes", []).append((fold, split, augment))

            def __len__(self):
                return 1202

        def fit(config, train_set, val_set, train_config, **kwargs):
            calls["fit"] = (train_config, kwargs)
            return "best"

        def evaluate(module, dataset, **kwargs):
            calls["evaluate"] = (module, kwargs)
            return {"test/loss": 1.0, "test_ema/cls/auroc": 0.5}

        monkeypatch.setattr(picai_run, "PicaiVolumes", Volumes)
        monkeypatch.setattr(picai_run, "fit", fit)
        monkeypatch.setattr(picai_run, "evaluate", evaluate)
        train = TrainConfig(epochs=416, batch_size=8)
        metrics = picai_run.run(1, tmp_path, train)

        train, kwargs = calls["fit"]
        assert calls["volumes"] == [
            (1, "train", True),
            (1, "val", False),
            (1, "val", False),
        ]
        assert (train.monitor, train.monitor_mode) == ("val_ema/cls/auroc", "max")
        assert train.out_dir == str(tmp_path) and train.zscore
        logger = kwargs.pop("logger")
        assert isinstance(logger, CSVLogger) and logger.save_dir == str(tmp_path)
        # 416 epochs of 150 batches, scored every 3,120 batches
        assert kwargs == {
            "accumulate_grad_batches": 1,
            "devices": 1,
            "check_val_every_n_epoch": None,
            "val_check_interval": 3120,
        }
        inspect.signature(lightning.Trainer).bind(**kwargs)  # what fit passes on
        assert calls["evaluate"] == ("best", {"devices": 1})
        assert metrics == {"val/loss": 1.0, "val_ema/cls/auroc": 0.5}

    def test_refuses_the_folder_of_an_earlier_run(self, tmp_path):
        (tmp_path / "last.ckpt").write_bytes(b"")
        with pytest.raises(FileExistsError):
            picai_run.run(0, tmp_path, TrainConfig(epochs=4))

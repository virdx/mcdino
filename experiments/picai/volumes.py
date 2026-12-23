"""PI-CAI bi-parametric prostate MRI from nnU-Net's preprocessed data.

The input is the output of :mod:`picai.prepare` after nnU-Net's planning and
preprocessing (default planner, ``3d_fullres``): per case ``{case}.b2nd``, the
T2W, ADC and high-b DWI volumes resampled to the plan's spacing
(3 x 0.5 x 0.5 mm) and z-scored per sequence, and ``data/cases.csv`` with the
csPCa label and the fold of every case.

Every case is cropped to 24 x 256 x 256 voxels around its centre (zero padded
where it is smaller). The training crops then get the data augmentation of
nnU-Net for volumes of thick slices (:mod:`lld_mmri.augmentation`); the model
z-scores every crop per channel (``TrainConfig.zscore``).
"""

import csv
from pathlib import Path

import blosc2
import numpy as np
import torch
from lld_mmri.augmentation import nnunet_transforms
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).with_name("data")
DATASET = "Dataset600_PICAI"
PLANS = "nnUNetPlans"
CHANNELS = ["T2W", "ADC", "DWI"]  # DWI: the high b-value image
CLASSES = ["no csPCa", "csPCa"]  # csPCa: clinically significant, ISUP >= 2
CROP = (24, 256, 256)  # voxels, 72 x 128 x 128 mm
N_FOLDS = 5


def read_cases(data_dir: Path = DATA_DIR) -> list[dict[str, str]]:
    """The rows of ``cases.csv``: ``case``, ``csPCa`` (0 or 1) and ``fold``."""
    with open(Path(data_dir) / "cases.csv", newline="") as f:
        return list(csv.DictReader(f))


def centre_crop(image: np.ndarray, size: tuple[int, ...]) -> np.ndarray:
    """``image`` (C, *spatial) cropped to ``size`` around its centre and zero
    padded where it is smaller, as float32. ``image`` may be any array that
    NumPy indexing reads from, such as a blosc2 array on disk."""
    out = np.zeros((image.shape[0], *size), dtype=np.float32)
    src, dst = [], []
    for n, s in zip(image.shape[1:], size):
        lo = (n - s) // 2
        src.append(slice(max(lo, 0), max(lo, 0) + min(n, s)))
        dst.append(slice(max(-lo, 0), max(-lo, 0) + min(n, s)))
    out[(slice(None), *dst)] = image[(slice(None), *src)]
    return out


class PicaiVolumes(Dataset):
    """Items ``(volume (3, 24, 256, 256), csPCa)`` of one fold.

    Args:
        fold: the validation fold, 0 to 4.
        split: ``"train"`` (the other four folds) or ``"val"`` (the fold).
        augment: apply the augmentation of nnU-Net.
        data_dir: the output of :mod:`picai.prepare` and of nnU-Net's
            preprocessing.
    """

    def __init__(
        self, fold: int, split: str, augment: bool = False, data_dir: Path = DATA_DIR
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}.")
        rows = [
            row
            for row in read_cases(data_dir)
            if (int(row["fold"]) == fold) == (split == "val")
        ]
        self.cases = [row["case"] for row in rows]
        self.labels = [int(row["csPCa"]) for row in rows]
        self.folder = (
            Path(data_dir) / "nnUNet_preprocessed" / DATASET / f"{PLANS}_3d_fullres"
        )
        self.transforms = nnunet_transforms(CROP[1]) if augment else None

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        image = blosc2.open(str(self.folder / f"{self.cases[i]}.b2nd"), mode="r")
        volume = torch.from_numpy(centre_crop(image, CROP))
        if self.transforms is not None:
            volume = self.transforms(image=volume)["image"]
        return volume, self.labels[i]

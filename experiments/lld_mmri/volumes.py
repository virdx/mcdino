"""LLD-MMRI liver lesions (Fig. 2d): 8 MRI phases of 32 x 224 x 224 voxels
around the lesion, 7 lesion classes.

The data is prepared by :mod:`lld_mmri.prepare` into ``DATA_DIR``. Each phase
is z-scored, then the training volumes get the data augmentation of nnU-Net
(:mod:`lld_mmri.augmentation`), whose noise is defined on z-scored
intensities.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from lld_mmri.augmentation import nnunet_transforms
from mcdino.train import zscore_per_channel

DATA_DIR = Path(__file__).with_name("data")
PHASES = ["C-pre", "C+A", "C+V", "C+Delay", "T2WI", "DWI", "InPhase", "OutPhase"]
CLASSES = [
    "hemangioma",
    "intrahepatic cholangiocarcinoma",
    "abscess",
    "metastasis",
    "cyst",
    "focal nodular hyperplasia",
    "hepatocellular carcinoma",
]
DEPTH, SIZE = 32, 224  # voxels of a volume: (DEPTH, SIZE, SIZE)
N_FOLDS = 5


class LLDVolumes(Dataset):
    """Items ``(volume (8, 32, 224, 224), class)`` of one fold.

    Args:
        fold: the validation fold, 0 to 4.
        split: ``"train"`` (the other four folds) or ``"val"`` (the fold).
        augment: apply the augmentation of nnU-Net (:mod:`lld_mmri.augmentation`).
        data_dir: the output of :mod:`lld_mmri.prepare`.
    """

    def __init__(
        self, fold: int, split: str, augment: bool = False, data_dir: Path = DATA_DIR
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}.")
        with open(data_dir / "cases.csv", newline="") as f:
            rows = [
                row
                for row in csv.DictReader(f)
                if (int(row["fold"]) == fold) == (split == "val")
            ]
        self.files = [data_dir / "volumes" / f"{row['case']}.npy" for row in rows]
        self.labels = [int(row["label"]) for row in rows]
        self.transforms = nnunet_transforms(SIZE) if augment else None

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        volume = torch.from_numpy(np.load(self.files[i]))
        volume = zscore_per_channel(volume[None])[0]
        if self.transforms is not None:
            volume = self.transforms(image=volume)["image"]
        return volume, self.labels[i]

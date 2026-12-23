# Adapted from nnU-Net v2 (Apache-2.0, Copyright 2019 DKFZ), with changes; see NOTICE.
"""MAMA-MIA breast DCE-MRI from nnU-Net's preprocessed data.

The input is the output of :mod:`mamamia.prepare` after nnU-Net's planning and
preprocessing (default planner, ``3d_fullres``): per case ``{case}.b2nd``, the
three DCE phases (pre-contrast, first and second post-contrast) resampled to
the plan's spacing (2 x 0.70 x 0.70 mm) and z-scored per phase,
``{case}_seg.b2nd`` with the tumour (1) on background (0), and ``{case}.pkl``,
nnU-Net's properties of the case (native spacing and crop, voxel coordinates
of the tumour).
"""

import json
import pickle
from pathlib import Path

import blosc2
import numpy as np
import torch
from torch.utils.data import Dataset

from mamamia.augmentation import initial_window, nnunet_transforms

DATA_DIR = Path(__file__).with_name("data")
DATASET = "Dataset524_MAMAMIA"
PREPROCESSED = DATA_DIR / "nnUNet_preprocessed" / DATASET
CHANNELS = ["DCE-pre", "DCE-post1", "DCE-post2"]
CLASSES = ["background", "tumour"]
PLANS = "nnUNetPlans"
N_FOLDS = 5
FOREGROUND_FRACTION = 0.33  # nnU-Net's oversample_foreground_percent, per patch


def plans(preprocessed: Path) -> dict:
    return json.loads((Path(preprocessed) / f"{PLANS}.json").read_text())


def plans_config(preprocessed: Path) -> dict:
    return plans(preprocessed)["configurations"]["3d_fullres"]


def case_dir(preprocessed: Path) -> Path:
    return Path(preprocessed) / plans_config(preprocessed)["data_identifier"]


def fold_cases(preprocessed: Path, fold: int, split: str) -> list[str]:
    """The cases of fold ``fold``: ``split`` is ``"train"`` or ``"val"``."""
    splits = json.loads((Path(preprocessed) / "splits_final.json").read_text())
    return list(splits[fold][split])


def load_case(preprocessed: Path, case: str) -> tuple[np.ndarray, dict]:
    """The preprocessed image (3, D, H, W) float32 of a case and nnU-Net's
    properties of it (native spacing, crop, shapes)."""
    folder = case_dir(preprocessed)
    image = blosc2.open(str(folder / f"{case}.b2nd"), mode="r")[:]
    with open(folder / f"{case}.pkl", "rb") as f:
        properties = pickle.load(f)
    return np.asarray(image, dtype=np.float32), properties


def _read_window(
    array: blosc2.NDArray, lower: list[int], size: tuple[int, ...], fill: float
) -> np.ndarray:
    """``array[:, lower : lower + size]``, filled with ``fill`` outside the array."""
    shape = array.shape[1:]
    src = tuple(
        slice(max(lo, 0), min(lo + n, s)) for lo, n, s in zip(lower, size, shape)
    )
    dst = tuple(slice(sl.start - lo, sl.stop - lo) for sl, lo in zip(src, lower))
    out = np.full((array.shape[0], *size), fill, dtype=np.float32)
    out[(slice(None), *dst)] = array[(slice(None), *src)]
    return out


class MamaMiaPatches(Dataset):
    """Training items ``(patch (3, *patch), labels (*patch))``, one random patch
    of case ``i`` per item, sampled and augmented as nnU-Net does, except that
    each patch is centred on a random tumour voxel with probability 0.33 (nnU-Net
    centres the last third of each batch on the foreground: half the patches at
    nnU-Net's batch size of 2); the others lie anywhere in the volume. The read window is larger
    than the patch so that rotation and scaling do not pull in padding.
    """

    def __init__(self, preprocessed: Path, fold: int, patch: tuple[int, ...]) -> None:
        self.folder = case_dir(Path(preprocessed))
        self.cases = fold_cases(Path(preprocessed), fold, "train")
        self.patch = tuple(patch)
        self.window = initial_window(self.patch)
        self.transforms = nnunet_transforms(self.patch)

    def __len__(self) -> int:
        return len(self.cases)

    def _lower_corner(
        self, shape: tuple[int, ...], case: str, rng: np.random.Generator
    ) -> list[int]:
        """nnU-Net's ``get_bbox``: the window's lower corner."""
        pad = [max(w - p, w - s) for w, p, s in zip(self.window, self.patch, shape)]
        lbs = [-p // 2 for p in pad]
        ubs = [s + p // 2 + p % 2 - w for s, p, w in zip(shape, pad, self.window)]
        if rng.random() < FOREGROUND_FRACTION:
            with open(self.folder / f"{case}.pkl", "rb") as f:
                locations = pickle.load(f)["class_locations"]
            labels = [k for k, v in locations.items() if len(v) > 0]
            if labels:
                voxels = locations[labels[rng.integers(len(labels))]]
                voxel = voxels[rng.integers(len(voxels))][1:]
                return [
                    max(lb, int(v) - w // 2)
                    for lb, v, w in zip(lbs, voxel, self.window)
                ]
        return [int(rng.integers(lb, ub + 1)) for lb, ub in zip(lbs, ubs)]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        case = self.cases[i]
        # from torch's generator, which the data loader seeds per worker from the run's seed
        rng = np.random.default_rng(int(torch.randint(2**62, ())))
        image = blosc2.open(str(self.folder / f"{case}.b2nd"), mode="r")
        seg = blosc2.open(str(self.folder / f"{case}_seg.b2nd"), mode="r")
        lower = self._lower_corner(image.shape[1:], case, rng)
        x = torch.from_numpy(_read_window(image, lower, self.window, 0.0))
        y = torch.from_numpy(_read_window(seg, lower, self.window, -1.0)).short()
        out = self.transforms(image=x, segmentation=y)
        return out["image"], out["segmentation"][0].long()

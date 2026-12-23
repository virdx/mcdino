"""CellPHIE single neurons: 14 channels of 64 x 64 pixels, upsampled to
224 x 224, and the gene knocked down in each cell (19 genes or the
non-targeting control).

The data is prepared by :mod:`cellphie.prepare` into ``DATA_DIR``. The
training loop z-scores every channel of every image; the training cells get
random flips and transpositions (the eight symmetries of the square: a cell
has no orientation).
"""

import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).with_name("data")
N_CHANNELS = 14  # 4 dyes and 10 antibodies, in the order of the release
CONTROL = "non-target"
# Class 0 is the control; the genes follow in alphabetical order.
GENES = [
    CONTROL,
    "ARPC3",
    "FAN1",
    "HRAS",
    "HSF1",
    "HTT",
    "IER5",
    "MAP4K4",
    "MINK1",
    "MLH1",
    "MSH3",
    "NCK1",
    "NCKAP1",
    "PGGT1B",
    "PPP2R1A",
    "PPP2R2B",
    "RAPGEF2",
    "SLC25A11",
    "SNX8",
    "WASL",
]
SPLITS = ("train", "val", "test")
SIZE = 224  # pixels of the model input, from crops of 64


def dihedral(image: torch.Tensor) -> torch.Tensor:
    """One of the eight symmetries of the square, at random: flips of both
    axes and a transposition. ``image``: ``(C, H, W)`` with ``H == W``."""
    flip_x, flip_y, transpose = torch.rand(3) < 0.5
    if flip_x:
        image = image.flip(-1)
    if flip_y:
        image = image.flip(-2)
    if transpose:
        image = image.transpose(-1, -2)
    return image


class CellPHIECells(Dataset):
    """Items ``(image (14, 224, 224), class)`` of one split.

    Args:
        split: ``"train"`` and ``"val"`` (10 % of the training cells of every
            class, for checkpoint selection) together are the training split
            of the benchmark; ``"test"`` is its test split.
        augment: random flips and transpositions (:func:`dihedral`).
        data_dir: the output of :mod:`cellphie.prepare`.
    """

    def __init__(
        self, split: str, augment: bool = False, data_dir: Path = DATA_DIR
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}.")
        with open(data_dir / "cells.csv", newline="") as f:
            rows = [row for row in csv.DictReader(f) if row["split"] == split]
        self.rows = [int(row["row"]) for row in rows]
        self.labels = [GENES.index(row["gene"]) for row in rows]
        self.images = np.load(data_dir / "images.npy", mmap_mode="r")
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        image = torch.from_numpy(np.asarray(self.images[self.rows[i]], np.float32))
        image = F.interpolate(
            image[None], size=(SIZE, SIZE), mode="bilinear", antialias=True
        )[0]
        if self.augment:
            image = dihedral(image)
        return image, self.labels[i]

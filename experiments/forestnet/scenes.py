"""ForestNet scenes from GEO-Bench (``m-forestnet``): 6 Landsat-8 bands of
332 x 332 pixels (15 m), resized to 224 x 224, and the driver of the
deforestation in the scene (12 classes).

The data is prepared by :mod:`forestnet.prepare` into ``DATA_DIR``. Every band
is standardized with the band statistics of GEO-Bench (not z-scored per
image: the absolute reflectance carries signal); the training scenes get
random flips and transpositions.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).with_name("data")
# The bands and their mean and standard deviation over the dataset, from the
# band_stats.json of GEO-Bench.
BANDS = ["02 - Blue", "03 - Green", "04 - Red", "05 - NIR", "06 - SWIR1", "07 - SWIR2"]
BAND_MEAN = [72.852258, 83.677155, 77.58181, 123.987442, 91.536942, 74.719202]
BAND_STD = [
    15.837172547567825,
    14.788812599596188,
    16.100543441881086,
    16.35234883118129,
    13.7882739778638,
    12.69131413539181,
]
N_CLASSES = 12
SPLITS = ("train", "valid", "test")  # the default partition of GEO-Bench
SIZE = 224  # pixels of the model input, from scenes of 332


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


class ForestNetScenes(Dataset):
    """Items ``(image (6, 224, 224), class)`` of one split.

    Args:
        split: ``"train"``, ``"valid"`` or ``"test"``, as in GEO-Bench.
        augment: random flips and transpositions (:func:`dihedral`).
        data_dir: the output of :mod:`forestnet.prepare`.
    """

    def __init__(
        self, split: str, augment: bool = False, data_dir: Path = DATA_DIR
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}.")
        self.images = np.load(data_dir / f"{split}_images.npy", mmap_mode="r")
        self.labels = np.load(data_dir / f"{split}_labels.npy").tolist()
        self.augment = augment
        self.mean = torch.tensor(BAND_MEAN)[:, None, None]
        self.std = torch.tensor(BAND_STD)[:, None, None]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        image = torch.from_numpy(np.asarray(self.images[i], np.float32))
        image = (image - self.mean) / self.std
        image = F.interpolate(
            image[None], size=(SIZE, SIZE), mode="bilinear", antialias=True
        )[0]
        if self.augment:
            image = dihedral(image)
        return image, self.labels[i]

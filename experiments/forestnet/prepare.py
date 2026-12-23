"""Turn the GEO-Bench release of ForestNet into the input of the model, in
``DATA_DIR``.

The source is the folder ``m-forestnet`` of GEO-Bench 1.0: one HDF5 file per
scene with its 6 Landsat-8 bands (332 x 332, uint8), ``label_map.json`` (the
scenes of every class), ``default_partition.json`` (the split) and
``band_stats.json``.

Writes ``{split}_images.npy`` ((N, 6, 332, 332), uint8; 6,464 / 989 / 993
scenes, 5.8 GB in total) and ``{split}_labels.npy`` for the splits ``train``,
``valid`` and ``test``, in the order of the partition.

    python -m forestnet.prepare --source <the m-forestnet folder>
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from forestnet.scenes import BAND_MEAN, BAND_STD, BANDS, DATA_DIR, N_CLASSES, SPLITS


def read_bands(path: Path) -> np.ndarray:
    """The bands of one scene, ``(6, H, W)`` in the order of ``BANDS``. The
    datasets of the file are named ``<band>_<acquisition date>``."""
    with h5py.File(path, "r") as f:
        names = {name.rsplit("_", 1)[0]: name for name in f}
        return np.stack([np.asarray(f[names[band]]) for band in BANDS])


def labels(source: Path) -> dict[str, int]:
    """The class of every scene, from ``label_map.json``."""
    label_map = json.loads((source / "label_map.json").read_text())
    return {scene: int(c) for c, scenes in label_map.items() for scene in scenes}


def prepare(source: Path, data_dir: Path = DATA_DIR) -> None:
    """Write the images and labels of every split of ``source`` to
    ``data_dir``."""
    stats = json.loads((source / "band_stats.json").read_text())
    for band, mean, std in zip(BANDS, BAND_MEAN, BAND_STD, strict=True):
        if not np.allclose([stats[band]["mean"], stats[band]["std"]], [mean, std]):
            raise ValueError(f"band statistics of {band} differ from scenes.py")
    label = labels(source)
    partition = json.loads((source / "default_partition.json").read_text())
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        scenes = partition[split]
        first = read_bands(source / f"{scenes[0]}.hdf5")
        images = np.lib.format.open_memmap(
            data_dir / f"{split}_images.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(scenes), *first.shape),
        )
        for i, scene in enumerate(scenes):
            images[i] = read_bands(source / f"{scene}.hdf5")
        images.flush()
        y = np.array([label[scene] for scene in scenes], dtype=np.int64)
        assert 0 <= y.min() and y.max() < N_CLASSES
        np.save(data_dir / f"{split}_labels.npy", y)
        print(f"{split}: {len(scenes)} scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--source", type=Path, required=True, help="the m-forestnet folder"
    )
    prepare(parser.parse_args().source)

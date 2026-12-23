"""Turn the CellPHIE release of CHAMMI-75 into the input of the model, in
``DATA_DIR``.

The source is ``CELLPHIE.pkl`` of CHAMMI-75 (3.5 GB): one row per neuron
with 14 channels of 64 x 64 pixels, the mask of its soma, the gene knocked
down in it and the benchmark split. As in the benchmark classifier of
CHAMMI-75 (``benchmarks/CellPHIE/classifier.py``), only the cells imaged on
day 28 are used, without the genes DGKE and GAS7, which leaves 57,021 cells.
As in its loader, every channel is multiplied by the soma mask, so that a
crop shows one cell.

Writes ``images.npy`` (57,021 x 14 x 64 x 64, uint8, 3.3 GB) and ``cells.csv``
(row in ``images.npy``, gene, split). The split ``val`` is 10 % of the
training cells of every gene, drawn with a fixed seed, for checkpoint
selection; ``train`` is the rest of the training cells, ``test`` the test
split of the benchmark.

    python -m cellphie.prepare --source <CELLPHIE.pkl>
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from cellphie.cells import DATA_DIR, GENES

DAY = "D28"
DROPPED_GENES = ("DGKE", "GAS7")
VAL_FRACTION = 0.1


def validation_cells(
    genes: np.ndarray, is_train: np.ndarray, seed: int = 0
) -> np.ndarray:
    """Which cells are held out for validation: a share ``VAL_FRACTION`` of
    the training cells of every gene, drawn without replacement."""
    rng = np.random.default_rng(seed)
    val = np.zeros(len(genes), dtype=bool)
    for gene in GENES:
        index = np.flatnonzero(is_train & (genes == gene))
        n_val = int(round(VAL_FRACTION * len(index)))
        val[rng.choice(index, n_val, replace=False)] = True
    return val


def splits(genes: np.ndarray, is_train: np.ndarray) -> list[str]:
    """``"train"``, ``"val"`` or ``"test"`` for every cell."""
    val = validation_cells(genes, is_train)
    return np.where(is_train, np.where(val, "val", "train"), "test").tolist()


def prepare(source: Path, data_dir: Path = DATA_DIR) -> None:
    """Write ``images.npy`` and ``cells.csv`` of the release ``source`` to
    ``data_dir``."""
    df = pd.read_pickle(source)
    keep = (df["Time"].astype(str) == DAY) & ~df["Gene"].astype(str).isin(DROPPED_GENES)
    df = df[keep].reset_index(drop=True)
    genes = df["Gene"].astype(str).to_numpy()
    if set(genes) != set(GENES):
        raise ValueError(f"unexpected genes in the release: {sorted(set(genes))}")
    print(f"{len(df)} cells")

    data_dir.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        data_dir / "images.npy", mode="w+", dtype=np.uint8, shape=(len(df), 14, 64, 64)
    )
    for i, (image, mask) in enumerate(zip(df["image"], df["soma_mask"], strict=True)):
        images[i] = np.asarray(image, np.uint8) * np.asarray(mask, np.uint8)[None]
    images.flush()

    split = splits(genes, df["train"].to_numpy() == 1)
    with open(data_dir / "cells.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "gene", "split"])
        writer.writerows(zip(range(len(df)), genes, split, strict=True))
    for name in ("train", "val", "test"):
        print(f"  {name}: {split.count(name)} cells")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True, help="CELLPHIE.pkl")
    prepare(parser.parse_args().source)

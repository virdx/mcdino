"""Crop the MAMA-MIA release to the volumes of the experiment, as an nnU-Net dataset.

The source is the public MAMA-MIA release: per case the DCE phases
(``images/<case>/<case>_000<i>.nii.gz``), the expert tumour segmentation
(``segmentations/expert/<case>.nii.gz``) and ``patient_info_files/<case>.json``
with a box around the breast of the primary tumour. Every case is cropped to a
window of 192 x 192 mm in-plane and at most 160 mm through-plane around that
box, at its native resolution and intensities.

Writes, under ``DATA_DIR``, nnU-Net's raw dataset
``nnUNet_raw/Dataset524_MAMAMIA`` (``imagesTr/<case>_000{0,1,2}.nii.gz``,
the pre-contrast and the first two post-contrast phases; ``labelsTr/<case>.nii.gz``,
the tumour mask; ``dataset.json``) and the five folds of the paper as
``nnUNet_preprocessed/Dataset524_MAMAMIA/splits_final.json``.

    python -m mamamia.prepare --source <the downloaded release>
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.model_selection import StratifiedKFold

from mamamia.volumes import CHANNELS, CLASSES, DATA_DIR, DATASET, N_FOLDS, PREPROCESSED

SEED = 20260522  # of the split of the official training cases into folds 1 to 4
# SHA-256 of the folds of the paper, the lines "<case>,<fold>" sorted by case
FOLDS_SHA256 = "70f4729f5f56912ea1de985af78608d91f301fb573de0d3722a2e65a2cf04b33"
RAW = DATA_DIR / "nnUNet_raw" / DATASET
# The window is placed on a grid in RAS orientation with these spacings (mm)
# and is this many voxels wide: 192 mm in-plane, at most 160 mm through-plane.
SPACING = {"in_plane": 0.75, "through_plane": 2.0}
WINDOW = {"in_plane": 256, "through_plane": 80}


def crop_box(image: sitk.Image, breast: dict[str, int]) -> tuple[list[int], list[int]]:
    """The window of a case, ``image[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]``
    in SimpleITK's index order, from the geometry of ``image`` and the
    ``breast_coordinates`` of its patient info file.

    The breast box is resampled to the RAS grid of 0.75 mm in-plane and 2 mm
    through-plane (nearest neighbour), and the window is placed on that grid:
    centred on the box, except that in axial images its anterior edge is that
    of the box, so that it reaches back from the breast into the chest. A
    window that would leave the image slides inwards; an axis shorter than the
    window is kept whole. The crop of ``image`` spans the centres of the
    window's corner voxels, rounded outwards to whole voxels of ``image``.
    """
    # The box of the release indexes SimpleITK's array (z, y, x) by its keys
    # "x", "y", "z"; the maxima are exclusive.
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    b = breast
    array[b["x_min"] : b["x_max"], b["y_min"] : b["y_max"], b["z_min"] : b["z_max"]] = 1
    mask = sitk.GetImageFromArray(array)
    mask.CopyInformation(image)
    mask = sitk.DICOMOrient(mask, "RAS")
    # The slices of the file are sagittal when its slice axis is left-right
    # (RAS axis 0), axial otherwise (RAS axis 2).
    slice_axis = np.abs(np.array(image.GetDirection()).reshape(3, 3)[:, 2])
    through = 0 if slice_axis.argmax() == 0 else 2
    kinds = ["through_plane" if a == through else "in_plane" for a in range(3)]
    spacing = [SPACING[k] for k in kinds]
    size = np.round(np.array(mask.GetSize()) * mask.GetSpacing() / spacing)
    grid = sitk.Resample(
        mask,
        size.astype(int).tolist(),
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        mask.GetOrigin(),
        spacing,
        mask.GetDirection(),
        0,
        mask.GetPixelID(),
    )
    voxels = np.nonzero(sitk.GetArrayViewFromImage(grid))[::-1]  # index order
    if voxels[0].size == 0:
        raise ValueError("the breast box is empty on the grid of the window")
    starts, ends = [], []
    for axis, (kind, n) in enumerate(zip(kinds, grid.GetSize())):
        width = WINDOW[kind]
        lo, hi = int(voxels[axis].min()), int(voxels[axis].max())
        if n <= width:
            start, end = 0, n
        else:
            if through == 2 and axis == 1:  # axial: RAS axis 1 points anterior
                start = hi + 1 - width
            else:
                start = (lo + hi) // 2 - width // 2
            start = min(max(start, 0), n - width)
            end = start + width
        starts.append(start)
        ends.append(end)
    to_image = np.linalg.inv(index_to_physical(image)) @ index_to_physical(grid)
    corners = np.array(
        [
            to_image @ [*corner, 1.0]
            for corner in product(*zip(starts, [e - 1 for e in ends]))
        ]
    )[:, :3]
    lo_ = [max(0, int(np.floor(v))) for v in corners.min(axis=0)]
    hi_ = [min(n, int(np.ceil(v)) + 1) for n, v in zip(image.GetSize(), corners.max(0))]
    return lo_, hi_


def index_to_physical(image: sitk.Image) -> np.ndarray:
    """The affine matrix (4, 4) from voxel indices to physical points."""
    matrix = np.eye(4)
    matrix[:3, :3] = np.reshape(image.GetDirection(), (3, 3)) * image.GetSpacing()
    matrix[:3, 3] = image.GetOrigin()
    return matrix


def prepare_case(source: Path, case: str) -> None:
    """Write the cropped phases and tumour mask of ``case`` to ``RAW``."""
    info = json.loads((source / "patient_info_files" / f"{case}.json").read_text())
    breast = {
        k: int(v) for k, v in info["primary_lesion"]["breast_coordinates"].items()
    }
    phases = [
        sitk.ReadImage(str(source / "images" / case / f"{case}_{i:04d}.nii.gz"))
        for i in range(len(CHANNELS))
    ]
    lo, hi = crop_box(phases[0], breast)
    window = tuple(slice(a, b) for a, b in zip(lo, hi))
    for i, phase in enumerate(phases):
        # The intensities and the data type of the release are kept.
        out = RAW / "imagesTr" / f"{case}_{i:04d}.nii.gz"
        sitk.WriteImage(phase[window], str(out), useCompression=True)
    label = sitk.ReadImage(str(source / "segmentations" / "expert" / f"{case}.nii.gz"))
    label = sitk.Cast(label[window] > 0, sitk.sitkUInt8)
    sitk.WriteImage(
        label, str(RAW / "labelsTr" / f"{case}.nii.gz"), useCompression=True
    )


def read_cases(source: Path) -> list[tuple[str, float, bool]]:
    """``(case, pCR, in the official test split)`` of every case of the release,
    sorted by case; pCR is NaN where the release has none."""
    with open(source / "train_test_splits.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    test = {r["test_split"] for r in rows if r["test_split"]}
    train = {r["train_split"] for r in rows if r["train_split"]}
    clinical = pd.read_excel(
        source / "clinical_and_imaging_info.xlsx", sheet_name="dataset_info"
    )
    pcr = dict(zip(clinical["patient_id"], clinical["pcr"]))
    return [(case, pcr[case], case in test) for case in sorted(train | test)]


def make_folds(cases: list[tuple[str, float, bool]]) -> dict[str, int]:
    """The validation fold of every case: 0 for the official test split, 1 to 4
    for a 4-fold split of the training cases, stratified by source (the prefix
    of the case) and pCR (missing counts as 0)."""
    folds = {case: 0 for case, _, test in cases if test}
    train = [(case, pcr) for case, pcr, test in cases if not test]
    strata = [
        f"{case.split('_')[0]}_pcr{min(int(0 if np.isnan(pcr) else pcr), 1)}"
        for case, pcr in train
    ]
    kfold = StratifiedKFold(n_splits=N_FOLDS - 1, shuffle=True, random_state=SEED)
    for k, (_, val) in enumerate(kfold.split(np.zeros(len(train)), strata), 1):
        for i in val:
            folds[train[i][0]] = k
    return folds


def folds_digest(folds: dict[str, int]) -> str:
    lines = "\n".join(f"{case},{fold}" for case, fold in sorted(folds.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def splits(folds: dict[str, int]) -> list[dict[str, list[str]]]:
    """nnU-Net's ``splits_final.json``: fold k validates on the cases of fold
    k and trains on all others."""
    return [
        {
            "train": sorted(c for c, f in folds.items() if f != k),
            "val": sorted(c for c, f in folds.items() if f == k),
        }
        for k in range(N_FOLDS)
    ]


def dataset_json(n: int) -> dict:
    """nnU-Net's ``dataset.json``. Channel names other than "CT" and "noNorm"
    get nnU-Net's z-score per image and channel."""
    return {
        "name": "MAMAMIA",
        "description": "MAMA-MIA DCE phases at native resolution, cropped to a "
        "window around the breast of the primary tumour",
        "reference": "https://github.com/LidiaGarrucho/MAMA-MIA",
        "licence": "CC BY-NC 4.0",
        "release": "1.0",
        "channel_names": {str(i): name for i, name in enumerate(CHANNELS)},
        "labels": {name: i for i, name in enumerate(CLASSES)},
        "numTraining": n,
        "file_ending": ".nii.gz",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--source", type=Path, required=True, help="the downloaded MAMA-MIA release"
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="processes, default: %(default)s"
    )
    args = parser.parse_args()

    folds = make_folds(read_cases(args.source))
    if folds_digest(folds) != FOLDS_SHA256:
        raise ValueError(
            "the folds differ from the paper's: is this release 1.0, and is "
            "scikit-learn's StratifiedKFold unchanged?"
        )
    (RAW / "imagesTr").mkdir(parents=True, exist_ok=True)
    (RAW / "labelsTr").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(prepare_case, args.source, case) for case in folds]
        for i, job in enumerate(jobs):
            job.result()
            if (i + 1) % 100 == 0:
                print(f"  {i + 1} / {len(jobs)}")
    (RAW / "dataset.json").write_text(json.dumps(dataset_json(len(folds)), indent=2))
    PREPROCESSED.mkdir(parents=True, exist_ok=True)
    (PREPROCESSED / "splits_final.json").write_text(json.dumps(splits(folds), indent=2))
    print(f"{len(folds)} cases in {RAW}")

"""Crop the LLD-MMRI volumes of Fig. 2d into ``DATA_DIR``.

The source is the MedSAM2 release of LLD-MMRI on the Hugging Face Hub
(``wanglab/LLD-MMRI-MedSAM2``): 498 patients with 8 MRI phases each, a lesion
class and a 3D lesion box per phase. Every phase is cropped in its own space:
a fixed box of 96 x 128 x 128 mm (z, y, x) around its own lesion box,
resampled to 32 x 224 x 224 voxels. So the eight phases are aligned on the
lesion without registration.

Writes ``volumes/<case>.npy`` per patient, (8, 32, 224, 224) in the dtype of
the release (uint8), 6.4 GB in total, and ``cases.csv`` (case, label, fold of
a 5-fold split of all patients, stratified by class).

    python -m lld_mmri.prepare --source <the downloaded release>
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import SimpleITK as sitk

from lld_mmri.volumes import DATA_DIR, DEPTH, N_FOLDS, PHASES, SIZE

ROI_MM = (128.0, 128.0, 96.0)  # x, y, z


class Case(NamedTuple):
    patient: str
    label: int
    files: dict[str, Path]  # by phase
    boxes: dict[str, dict[str, float]]  # 3D lesion box by phase, in its voxels


def crop_phase(path: Path, box: dict[str, float]) -> np.ndarray:
    """The ROI around the centre of the lesion ``box`` (in the voxels of this
    phase), ``(DEPTH, SIZE, SIZE)``, linearly resampled."""
    image = sitk.ReadImage(str(path))
    centre = image.TransformContinuousIndexToPhysicalPoint(
        [(box[f"{a}_min"] + box[f"{a}_max"]) / 2 for a in "xyz"]
    )
    size = (SIZE, SIZE, DEPTH)
    spacing = [mm / n for mm, n in zip(ROI_MM, size, strict=True)]
    direction = np.array(image.GetDirection()).reshape(3, 3)
    half = np.array([(n - 1) * s / 2 for n, s in zip(size, spacing, strict=True)])
    grid = sitk.Image(size, image.GetPixelID())
    grid.SetSpacing(spacing)
    grid.SetDirection(image.GetDirection())
    grid.SetOrigin(tuple(np.array(centre) - direction @ half))
    roi = sitk.Resample(image, grid, sitk.Transform(), sitk.sitkLinear, 0.0)
    return sitk.GetArrayFromImage(roi)


def find_cases(source: Path) -> list[Case]:
    """Every patient with all phases, sorted by patient."""
    # The patient IDs are spelled with and without "-" ("MR-123" and "MR123").
    files: dict[str, dict[str, Path]] = {}
    for f in (source / "images").glob("*.nii.gz"):
        # e.g. MR-123_1_C+A_0000.nii.gz: patient, series, phase
        match = re.match(r"(MR-?\d+)_\d+_(.+)_0000\.nii\.gz$", f.name)
        if match:
            patient = match.group(1).replace("-", "")
            files.setdefault(patient, {})[match.group(2)] = f
    annotation = json.loads((source / "LLD_MMRI_Annotation.json").read_text())
    cases = []
    for patient, series in annotation["Annotation_info"].items():
        patient = patient.replace("-", "")
        label, boxes = None, {}
        for entry in series:  # one per phase, with one lesion each
            for lesion in (entry["annotation"].get("lesion") or {}).values():
                label = lesion["category"]
                # "In Phase" in the annotation is "InPhase" in the file names.
                boxes[entry["phase"].replace(" ", "")] = lesion["bbox"]["3D_box"]
        phases = files.get(patient, {})
        if label is not None and set(PHASES) <= set(phases) & set(boxes):
            cases.append(Case(patient, label, phases, boxes))
    return sorted(cases, key=lambda case: case.patient)


def stratified_folds(labels: list[int], seed: int = 12345) -> list[int]:
    """Fold of each case: the cases of every class are shuffled and dealt to
    the folds in turn."""
    labels_ = np.asarray(labels)
    folds = np.zeros(len(labels_), dtype=int)
    rng = np.random.default_rng(seed)
    for label in np.unique(labels_):
        index = np.flatnonzero(labels_ == label)
        rng.shuffle(index)
        folds[index] = np.arange(len(index)) % N_FOLDS
    return folds.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()

    cases = find_cases(args.source)
    print(f"{len(cases)} patients")
    (DATA_DIR / "volumes").mkdir(parents=True, exist_ok=True)
    rows = []
    folds = stratified_folds([case.label for case in cases])
    for i, (case, fold) in enumerate(zip(cases, folds, strict=True)):
        name = f"LLD_{i:04d}"
        volume = np.stack([crop_phase(case.files[p], case.boxes[p]) for p in PHASES])
        np.save(DATA_DIR / "volumes" / f"{name}.npy", volume)
        rows.append({"case": name, "label": case.label, "fold": fold})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} / {len(cases)}")
    with open(DATA_DIR / "cases.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "label", "fold"])
        writer.writeheader()
        writer.writerows(rows)

"""Convert the public PI-CAI data to the input of the experiment, as an nnU-Net dataset.

The sources are public (see the README):

- the images of the PI-CAI Public Training and Development Dataset, the five
  zip files of its Zenodo record unpacked into one folder
  (``<images>/<patient>/<case>_{t2w,adc,hbv}.mha``, with ``<case>`` being
  ``<patient>_<study>``);
- a clone of ``picai_labels``: the csPCa label of every case (column
  ``case_csPCa`` of ``clinical_information/marksheet.csv``) and the
  human-expert delineations of the csPCa lesions
  (``csPCa_lesion_delineations/human_expert/``);
- the official 5-fold cross-validation split of the 1,500 cases in
  ``picai_baseline`` (``src/picai_baseline/splits/picai/splits.json``).

Writes, under ``DATA_DIR``, nnU-Net's raw dataset ``nnUNet_raw/Dataset600_PICAI``
(``imagesTr/<case>_000{0,1,2}.nii.gz``: the axial T2W image as released, and the
ADC map and the high b-value DWI resampled to the grid of the T2W image;
``labelsTr/<case>.nii.gz``: the csPCa lesions; ``dataset.json``) and
``cases.csv`` (case, csPCa, fold).

    python -m picai.prepare --images <images> --labels <picai_labels> \\
        --splits <picai_baseline>/src/picai_baseline/splits/picai/splits.json
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import SimpleITK as sitk

from picai.volumes import CHANNELS, DATA_DIR, DATASET

RAW = DATA_DIR / "nnUNet_raw" / DATASET
SEQUENCES = ["t2w", "adc", "hbv"]  # file names of the release, in channel order
N_CASES, N_POSITIVE = 1500, 425  # of the official split
# The human-expert delineations: on the T2W grid and ISUP-graded (0, 2 to 5) for
# 1,295 cases, and binary (0, 1) for the other 205, all csPCa positive (Pooch et
# al., 2025). Any value above 0 is a csPCa lesion in both.
DELINEATIONS = ["resampled", "Pooch25"]


def read_cases(splits: Path, marksheet: Path) -> list[dict[str, int | str]]:
    """Every case of the split with its csPCa label and its validation fold,
    sorted by case. Refuses a split other than the official one of the 1,500
    cases (``splits/picai_nnunet`` of picai_baseline leaves out 205 positives)."""
    folds: dict[str, int] = {}
    for k, split in enumerate(json.loads(Path(splits).read_text())):
        for case in split["val"]:
            if case in folds:
                raise ValueError(f"{case} is validated in folds {folds[case]} and {k}")
            folds[case] = k
    with open(marksheet, newline="") as f:
        cspca = {
            f"{row['patient_id']}_{row['study_id']}": int(row["case_csPCa"] == "YES")
            for row in csv.DictReader(f)
        }
    rows = [{"case": c, "csPCa": cspca[c], "fold": folds[c]} for c in sorted(folds)]
    positives = sum(int(row["csPCa"]) for row in rows)
    if (len(rows), positives) != (N_CASES, N_POSITIVE):
        raise ValueError(
            f"{splits} has {len(rows)} cases, {positives} with csPCa; the official "
            f"split (splits/picai/splits.json) has {N_CASES}, {N_POSITIVE} with csPCa."
        )
    return rows


def on_grid(image: sitk.Image, reference: sitk.Image, interpolator: int) -> sitk.Image:
    """``image`` resampled to the voxel grid of ``reference``, 0 outside it."""
    return sitk.Resample(
        image, reference, sitk.Transform(), interpolator, 0.0, image.GetPixelID()
    )


def lesion_mask(labels: Path, case: str, reference: sitk.Image) -> sitk.Image:
    """The csPCa lesions (1) of ``case`` on the grid of ``reference``, from its
    human-expert delineation in ``picai_labels`` (nearest neighbour)."""
    for folder in DELINEATIONS:
        path = labels / "csPCa_lesion_delineations" / "human_expert" / folder
        if (path / f"{case}.nii.gz").exists():
            mask = sitk.ReadImage(str(path / f"{case}.nii.gz"))
            return on_grid(mask > 0, reference, sitk.sitkNearestNeighbor)
    raise FileNotFoundError(f"{case}: no human-expert delineation in {labels}")


def prepare_case(images: Path, labels: Path, case: str) -> bool:
    """Write the three sequences and the lesion mask of ``case`` to ``RAW``;
    return whether the mask has a lesion."""
    folder = images / case.split("_")[0]
    t2w = sitk.ReadImage(str(folder / f"{case}_t2w.mha"))
    out = RAW / "imagesTr"
    sitk.WriteImage(t2w, str(out / f"{case}_0000.nii.gz"), useCompression=True)
    for i, sequence in enumerate(SEQUENCES[1:], start=1):
        image = sitk.ReadImage(str(folder / f"{case}_{sequence}.mha"), sitk.sitkFloat32)
        image = on_grid(image, t2w, sitk.sitkLinear)
        sitk.WriteImage(image, str(out / f"{case}_{i:04d}.nii.gz"), useCompression=True)
    mask = lesion_mask(labels, case, t2w)
    sitk.WriteImage(mask, str(RAW / "labelsTr" / f"{case}.nii.gz"), useCompression=True)
    return bool(sitk.GetArrayViewFromImage(mask).any())


def dataset_json(n: int) -> dict:
    """nnU-Net's ``dataset.json``. Channel names other than "CT" and "noNorm"
    get nnU-Net's z-score per image and channel."""
    return {
        "name": "PICAI",
        "description": "PI-CAI Public Training and Development Dataset: axial "
        "T2W, ADC and high b-value DWI on the T2W grid, human-expert csPCa lesions",
        "reference": "https://pi-cai.grand-challenge.org/",
        "licence": "CC BY-NC 4.0",
        "release": "2.0",
        "channel_names": {str(i): name for i, name in enumerate(CHANNELS)},
        "labels": {"background": 0, "csPCa": 1},
        "numTraining": n,
        "file_ending": ".nii.gz",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--images", type=Path, required=True, help="the unpacked images"
    )
    parser.add_argument(
        "--labels", type=Path, required=True, help="the clone of picai_labels"
    )
    parser.add_argument(
        "--splits", type=Path, required=True, help="splits/picai/splits.json"
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="processes, default: %(default)s"
    )
    args = parser.parse_args()

    marksheet = args.labels / "clinical_information" / "marksheet.csv"
    rows = read_cases(args.splits, marksheet)
    (RAW / "imagesTr").mkdir(parents=True, exist_ok=True)
    (RAW / "labelsTr").mkdir(parents=True, exist_ok=True)
    lesions = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {
            row["case"]: pool.submit(
                prepare_case, args.images, args.labels, row["case"]
            )
            for row in rows
        }
        for i, (case, job) in enumerate(jobs.items()):
            lesions[case] = job.result()
            if (i + 1) % 100 == 0:
                print(f"  {i + 1} / {len(jobs)}")
    # A case has csPCa if and only if its delineation has a lesion.
    wrong = [row["case"] for row in rows if lesions[row["case"]] != row["csPCa"]]
    if wrong:
        raise ValueError(f"lesion masks that contradict case_csPCa: {wrong}")
    (RAW / "dataset.json").write_text(json.dumps(dataset_json(len(rows)), indent=2))
    with open(DATA_DIR / "cases.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "csPCa", "fold"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} cases in {RAW}")

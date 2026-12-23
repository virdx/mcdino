# PI-CAI (Sec. 5.1, Table 2)

Classification of clinically significant prostate cancer (csPCa, ISUP grade
group 2 or higher) in prostate MRI. The data is the PI-CAI Public Training and
Development Dataset, 1,500 cases. Each case has three channels: the axial
T2-weighted image (T2W), the ADC map and the high b-value diffusion-weighted
image (DWI).

## Setup

The data comes from three public sources, none of which this repository
contains:

- **Images**: the [PI-CAI Public Training and Development Dataset](https://zenodo.org/records/6624726)
  (v2.0, five zip files, 27 GB), under CC BY-NC 4.0, for non-commercial use.
- **Labels**: [`picai_labels`](https://github.com/DIAGNijmegen/picai_labels),
  under CC BY-NC 4.0. The label of a case is `case_csPCa` of
  `clinical_information/marksheet.csv`. The human-expert delineations of the
  csPCa lesions fill the label slot nnU-Net requires; the classifier never sees
  them.
- **Folds**: the official 5-fold cross-validation split of the 1,500 cases,
  `src/picai_baseline/splits/picai/splits.json` of
  [`picai_baseline`](https://github.com/DIAGNijmegen/picai_baseline), under
  Apache-2.0.

If you use the data, cite the PI-CAI study (Saha et al., Lancet Oncology 25,
2024), the dataset (Saha et al., Zenodo, doi:10.5281/zenodo.6624726) and, for
the delineations of 205 positive cases, Pooch et al. (medRxiv, 2025), as
`picai_labels` asks.

`prepare.py` writes nnU-Net's raw dataset `Dataset600_PICAI`, with the T2W
image as released, the ADC map and the DWI resampled to the T2W grid (linear
interpolation) and the csPCa lesions as the label, and `cases.csv`, with the
csPCa label and the validation fold of every case. nnU-Net v2 (we used 2.8.1)
then plans and preprocesses the dataset with its default planner
(3 x 0.5 x 0.5 mm, z-score per case and sequence):

```bash
# in the root of this repository, next to the five zip files of the Zenodo record
pip install -e ".[experiments]" nnunetv2
git clone https://github.com/DIAGNijmegen/picai_labels
git clone https://github.com/DIAGNijmegen/picai_baseline
for f in picai_public_images_fold*.zip; do unzip -q "$f" -d images; done
cd experiments
python -m picai.prepare --images ../images --labels ../picai_labels \
    --splits ../picai_baseline/src/picai_baseline/splits/picai/splits.json
export nnUNet_raw=$PWD/picai/data/nnUNet_raw
export nnUNet_preprocessed=$PWD/picai/data/nnUNet_preprocessed
export nnUNet_results=$PWD/picai/data/nnUNet_results  # required by nnU-Net, not used
nnUNetv2_plan_and_preprocess -d 600 -c 3d_fullres --verify_dataset_integrity
```

The outputs (about 120 GB) go to `experiments/picai/data/`. The DINOv3
weights are gated, see [Installation](../../README.md#installation).

## Usage

Train and validate one fold, from `experiments/`:

```bash
python -m picai.run --fold 0
```

Models are trained on the central 24 x 256 x 256 voxels (72 x 128 x 128
mm) of each preprocessed case, augmented as nnU-Net does (without brightness
and contrast, since the z-score would undo them anyway), in batches of 8
volumes. The budget is that of the baselines: 1,000 nnU-Net epochs (250 steps
of 2 patches), equating to 417 epochs in our setup.

At 20 points evenly spaced over the run, the main and the EMA weights are
scored on the validation fold with the AUROC of csPCa, and the checkpoint with
the best AUROC of the EMA weights is kept. Its metrics go to
`runs/picai_f<fold>/val_metrics.json`, for the main (`val/...`) and the EMA
weights (`val_ema/...`), and every evaluation goes to
`runs/picai_f<fold>/lightning_logs/version_0/metrics.csv`. The paper uses
folds 0, 1 and 2 and reports the epoch with the
best mean AUROC over the three folds.

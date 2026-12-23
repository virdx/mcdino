# MAMA-MIA (Sec. 5.1, Table 3)

Segmentation of breast tumours in dynamic contrast-enhanced (DCE) MRI. The data
is MAMA-MIA, 1,506 patients. Each case has three channels: the pre-contrast
phase and the first two post-contrast phases.

## Setup

The MAMA-MIA dataset is released under CC BY-NC 4.0, for non-commercial use.
Download it from its [Synapse project](https://www.synapse.org/Synapse:syn60868042)
and cite the dataset (Garrucho et al., Scientific Data 12, 2025), the challenge
(Garrucho et al., IEEE TMI, 2026) and the TCIA collections it is built from, as
listed in the [MAMA-MIA repository](https://github.com/LidiaGarrucho/MAMA-MIA).

`prepare.py` crops every case to a window around the breast of the primary
tumour (192 x 192 mm in-plane, at most 160 mm through-plane, at native
resolution and intensities) and writes nnU-Net's raw dataset
`Dataset524_MAMAMIA` with the five folds of the paper.
nnU-Net v2 (we used 2.8.1) then plans and preprocesses the dataset with its
default planner (2 x 0.70 x 0.70 mm, z-score per case and phase):

```bash
pip install -e ".[experiments]" nnunetv2
cd experiments
python -m mamamia.prepare --source <release>
export nnUNet_raw=$PWD/mamamia/data/nnUNet_raw
export nnUNet_preprocessed=$PWD/mamamia/data/nnUNet_preprocessed
export nnUNet_results=$PWD/mamamia/data/nnUNet_results  # required by nnU-Net, not used
nnUNetv2_plan_and_preprocess -d 524 -c 3d_fullres --verify_dataset_integrity
```

The outputs go to `experiments/mamamia/data/`. The DINOv3 weights are gated,
see [Installation](../../README.md#installation).

## Usage

Train and score one fold, from `experiments/`:

```bash
python -m mamamia.run --fold 1
```

A run trains on nnU-Net's planned patch (56 x 192 x 192 voxels), centred on the
tumour with probability 0.33 and augmented as nnU-Net does, in batches of 8
patches on one GPU. The training budget is 1,000 nnU-Net epochs (250 steps of
2 patches), which equates to 415 epochs in our setup.

At 20 epochs evenly spaced over the run, the main and the EMA weights are
scored on the validation fold with the tumour Dice on the native grid of each
case. Every evaluation goes to `runs/mamamia_f<fold>/val_metrics.jsonl`, and
the Dice of every case to `runs/mamamia_f<fold>/cases/`. The paper uses folds
0, 1 and 2 and reports the epoch with the best
mean Dice over the three folds.

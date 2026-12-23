# LLD-MMRI (Sec. 3, Fig. 2d)

Where to fuse on radiology data: liver lesions in multi-phase MRI from LLD-MMRI,
498 patients with 8 phases each (pre-contrast, arterial, venous, delayed, T2,
DWI, in-phase and out-of-phase), classified into 7 lesion types.

Each point of Fig. 2d is one training run (`run.py`) of DINOv3 ViT-L/16 at one
fusion depth k, from early (k = 0) to late fusion (k = 24).

## Setup

LLD-MMRI is for non-commercial research only
([CC BY-NC 4.0 and agreement](https://github.com/LMMMEng/LLD-MMRI-Dataset#agreement)),
which also forbids sharing it or crops of it; cite LLD-MMRI and MedSAM2 when
you use it. This repository does not contain it.

We use the MedSAM2 release of LLD-MMRI on the Hugging Face Hub
(`wanglab/LLD-MMRI-MedSAM2`, 18 GB): 3,984 NIfTI volumes (498 patients x 8
phases, each already windowed to 8 bit) and `LLD_MMRI_Annotation.json`, with
the lesion class of every patient and a 3D box around the lesion in every
phase. `prepare.py` turns it into the input of the model:

1. **Crop.** The phases are acquired on different grids, with different
   spacings. Every phase is cropped in its own space: a fixed box of
   96 x 128 x 128 mm (z, y, x) around the centre of its lesion box, linearly
   resampled to 32 x 224 x 224 voxels (3 x 0.57 x 0.57 mm). So the eight
   phases are aligned on the lesion without registration, and the lesion
   keeps its physical size. Lesions larger than the box are clipped.
2. **Stack.** The 8 phases of a patient form one volume (8, 32, 224, 224),
   uint8, saved as `data/volumes/LLD_<i>.npy` (6.4 GB for all patients).
3. **Split.** A 5-fold split of all 498 patients, stratified by class with a
   fixed seed (not the official split of LLD-MMRI), in `data/cases.csv`
   (case, label, fold).

Download the release and prepare it:

```bash
pip install -e ".[experiments]"
hf download wanglab/LLD-MMRI-MedSAM2 --repo-type dataset --local-dir <release>
cd experiments
python -m lld_mmri.prepare --source <release>
```

The outputs go to `experiments/lld_mmri/data/`. The DINOv3 weights are gated,
see [Installation](../../README.md#installation).

## Usage

Train and validate one fusion depth, from `experiments/`:

```bash
python -m lld_mmri.run --fusion-depth 12
```

`--fusion-depth` is k, from 0 (early) to 24 (late fusion); `--fold` is the
validation fold (default 0, as in Fig. 2d). A run trains on the other four
folds for 300 epochs with batches of 8 volumes and the data augmentation of
nnU-Net (without brightness and contrast, which the z-score of every input
undoes), on one GPU; `--batch-size` sets the volumes per step, and the
gradients accumulate to 8.

The run keeps an EMA of the weights (decay 0.999). The checkpoint with the
best macro-F1 of the EMA weights on the validation fold is kept. There is no
separate test set: the checkpoint is selected and the result is reported on
the same fold. Its metrics on that fold go to
`runs/lld_mmri_f<fold>_k<k>/val_metrics.json`, for the trained (`val/...`)
and the EMA weights (`val_ema/...`). The paper reports the better of the two
(`val/cls/f1`, `val_ema/cls/f1`).

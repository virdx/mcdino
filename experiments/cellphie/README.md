# CellPHIE (Sec. 5.2)

Gene knock-downs in single neurons from CellPHIE. There are 57,021 cells imaged
on day 28, each with 14 channels (4 dyes and 10 antibodies) of 64 x 64 pixels.
Each neuron carries a CRISPRi knock-down of one of 19 genes or a non-targeting
control. The metric of the benchmark is the AUROC of "this gene vs. the
control", averaged over the 19 genes.

`run.py` trains mcDINO and tests it. The paper reports a gene-vs-control AUROC
of 90.3 ± 0.2 for DINOv3 ViT-L/16 (mean and standard deviation of three
seeds).

## Setup

CellPHIE is part of CHAMMI-75
([CaicedoLab/CHAMMI-75](https://github.com/CaicedoLab/CHAMMI-75)). Cite
CHAMMI-75 and CellPHIE when you use it. This repository does not contain it.

The release is one pandas pickle, `CELLPHIE.pkl` (3.5 GB), on the public S3
bucket of CHAMMI-75. `prepare.py` turns it into the input of the model:

1. **Cells.** The benchmark classifier of CHAMMI-75
   (`benchmarks/CellPHIE/classifier.py`) keeps only the cells of day 28 and
   drops the genes DGKE and GAS7. We do the same, which leaves 57,021 cells in
   20 classes (the control is class 0).
2. **Masks.** As in the loader of CHAMMI-75, every channel is multiplied by the
   soma mask of the cell, so that a crop shows one neuron. The crops are saved
   as `data/images.npy` (57,021 x 14 x 64 x 64, uint8, 3.3 GB).
3. **Split.** The train and test split of the benchmark. 10 % of the training
   cells of every class are held out for checkpoint selection, drawn with a
   fixed seed. This gives 41,203 training, 4,579 validation and 11,239 test
   cells, listed in `data/cells.csv` (row, gene, split).

Download the release and prepare it:

```bash
pip install -e ".[experiments]"
curl -O https://chammi-data.s3.amazonaws.com/CHAMMI-75/CHAMMI-75_test/CELLPHIE/CELLPHIE.pkl
cd experiments
python -m cellphie.prepare --source <path to CELLPHIE.pkl>
```

The outputs go to `experiments/cellphie/data/`. The DINOv3 weights are gated,
see [Installation](../../README.md#installation).

## Usage

Train and test, from `experiments/`:

```bash
python -m cellphie.run
```

The model is the mcDINO recipe for 14 channels:

- DINOv3 ViT-L/16, fusion after block 12, rank-8 LoRA.
- Muon + AdamW, both at 5e-4.

The crops are upsampled to 224 x 224 pixels and z-scored per channel. The
training cells get random flips and transpositions.

Training runs for 15 epochs with batches of 32 cells, 200 warm-up steps and an
EMA of the weights (decay 0.999). `--batch-size` sets the cells per GPU step
and `--devices` the number of GPUs; the gradients accumulate to 32. On one
RTX 6000 Ada (48 GB) with batch 8, an epoch takes about 40 minutes.

After every epoch, the run computes the metric of the EMA weights on the
validation cells (`val_ema/cls/gene_auroc`) and keeps the best checkpoint.
That checkpoint is tested on the test split. The result goes to
`runs/cellphie/test_metrics.json`; the number in the table is
`test_ema/cls/gene_auroc`. `--seed` sets the seed.

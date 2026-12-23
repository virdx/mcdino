# ForestNet (Sec. 5.3)

The drivers of deforestation in Indonesia, from ForestNet as released in
GEO-Bench (`m-forestnet`). There are 8,446 Landsat-8 scenes, each with 6
bands (blue, green, red, NIR, SWIR1, SWIR2) of 332 x 332 pixels at 15 m. Each
scene is classified into one of 12 drivers, such as oil palm plantation,
small-scale agriculture or mining. The metric is the test accuracy.

`run.py` trains mcDINO and tests it. The paper reports 61.6 ± 0.5 % test
accuracy for DINOv3 ViT-L/16 (mean and standard deviation of three seeds).

## Setup

GEO-Bench is under CC BY 4.0. Cite GEO-Bench and ForestNet when you use it.
This repository does not contain it.

Download `classification_v1.0/m-forestnet.zip` (1.9 GB) of GEO-Bench 1.0 from
the Hugging Face Hub (`recursix/geo-bench-1.0`) and unpack it. The folder
`m-forestnet` holds one HDF5 file per scene, the class of every scene
(`label_map.json`), the split (`default_partition.json`) and the band
statistics (`band_stats.json`). `prepare.py` turns it into the input of the
model:

1. **Bands.** The 6 bands of every scene, uint8, stacked in a fixed order.
2. **Split.** The default partition of GEO-Bench: 6,464 training, 989
   validation and 993 test scenes, saved as `data/{train,valid,test}_images.npy`
   ((N, 6, 332, 332), 5.6 GB in total) and `data/{split}_labels.npy`.

Download the release and prepare it:

```bash
pip install -e ".[experiments]"
hf download recursix/geo-bench-1.0 classification_v1.0/m-forestnet.zip \
    --repo-type dataset --local-dir <release>
unzip <release>/classification_v1.0/m-forestnet.zip -d <release>
cd experiments
python -m forestnet.prepare --source <release>/m-forestnet
```

The outputs go to `experiments/forestnet/data/`. The DINOv3 weights are gated,
see [Installation](../../README.md#installation).

## Usage

Train and test, from `experiments/`:

```bash
python -m forestnet.run
```

The model is the mcDINO recipe for 6 bands:

- DINOv3 ViT-L/16, fusion after block 12, rank-8 LoRA.
- Muon + AdamW, both at 5e-4.

Every band is standardized with the band statistics of GEO-Bench, not z-scored
per image (`TrainConfig(zscore=False)`), because the absolute reflectance
carries signal. The scenes are resized to 224 x 224 pixels, and the training
scenes get random flips and transpositions.

Training runs for 40 epochs with batches of 8 scenes, 200 warm-up steps and an
EMA of the weights (decay 0.999). `--batch-size` sets the scenes per GPU step
and `--devices` the number of GPUs; the gradients accumulate to 8.

The run keeps the checkpoint with the best accuracy of the EMA weights on the
validation split (`val_ema/cls/accuracy`) and tests it on the test split. The
result goes to `runs/forestnet/test_metrics.json`; the number in the table is
`test_ema/cls/accuracy`. `--seed` sets the seed.

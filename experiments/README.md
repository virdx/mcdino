# Experiments

This directory holds the code behind results of the paper. It uses the
`mcdino` package as a user does and is not installed with it. Each
experiment has its own README with the data preparation, the command and the
number to expect.

| Directory | Result |
|---|---|
| [`chess_study`](chess_study) | The controlled chess study (Sec. 3, Fig. 2a and 2b) |
| [`lld_mmri`](lld_mmri) | Fusion-depth sweep on LLD-MMRI liver MRI (Sec. 3, Fig. 2d) |
| [`picai`](picai) | mcDINO on PI-CAI prostate MRI cancer classification (Sec. 5.1, Table 2) |
| [`mamamia`](mamamia) | mcDINO on MAMA-MIA breast MRI tumour segmentation (Sec. 5.1, Table 3) |
| [`cellphie`](cellphie) | mcDINO on the CellPHIE microscopy benchmark (Sec. 5.2) |
| [`forestnet`](forestnet) | mcDINO on the ForestNet remote-sensing benchmark of GEO-Bench (Sec. 5.3) |
| [`channel_alignment`](channel_alignment) | The channel alignment `A(l)` (Sec. 5.4, Fig. 4) |

Install the additional dependencies with `pip install ".[experiments]"`.

## Training settings of the paper

The model, the heads and the optimizer are the same for every dataset, and
they are the defaults of the package: DINOv3 ViT-L/16, fusion after block 12
of 24, LoRA of rank 8, Muon on the LoRA weights and AdamW on all other
trained parameters, both at a learning rate of 5e-4 with a weight decay of
0.005. The learning rate warms up linearly and then follows a cosine decay to
1 % of its peak, gradients are clipped to norm 1 (12 for MAMA-MIA, as in
nnU-Net), and an exponential moving average of the weights (decay 0.999) is
tracked and evaluated.

What changes between datasets is the training loop (Table 7 of the paper).
These are the fields of `TrainConfig` to set for your own data:

| Field | Radiology | Microscopy | Remote sensing |
|---|---|---|---|
| Effective batch size | 8 | 32 | 8 |
| Warm-up steps | 500 | 200 | 200 |
| Epochs | 180 to 500 | 1 to 15 | 10 to 375 |
| Input | 3D volumes, e.g. 32 × 224 × 224 | resized to 224 × 224 | resized to 224 × 224, or 256 × 256 |
| Augmentation | nnU-Net default, or affine and intensity | flips, 90° rotations | flips, 90° rotations |
| Normalization | per image and channel | per image and channel | per band, with the statistics of GEO-Bench |

The checkpoint is selected by the validation score of each benchmark
(`TrainConfig.monitor`, e.g. `"val_ema/cls/auroc"` with
`monitor_mode="max"`), not by the validation loss, which is the default of
the package. The `run.py` of each experiment shows the complete settings of
one benchmark.

## Fusion baselines

The paper compares mid fusion with early, late and continuous fusion. The
same config expresses all of them, so you can run this comparison on your own
data. Only the encoder changes:

```python
from mcdino.config import LoRA

def with_encoder(config, **changes):
    return config.model_copy(
        update={"encoder": config.encoder.model_copy(update=changes)}
    )

L = 24  # blocks of ViT-L; 12 for ViT-S and ViT-B
late = with_encoder(config, fusion_depth=L)
continuous = with_encoder(config, fusion_depth=None, continuous_fusion=True)
# With C != 3, early fusion has a new patch embedding, which must train.
early = with_encoder(config, fusion_depth=0, finetune=LoRA(train_patch_embed=True))
```

- **Early fusion** (`fusion_depth=0`) stacks all channels at the input.
- **Late fusion** (`fusion_depth=L`) runs the full backbone once per channel
  and fuses after the last block.
- **Continuous fusion** lets the tokens of all channels attend to each other
  in every block. It works with the classification head only.

With `L` blocks, `C` channels and fusion depth `k`, one image costs
`L + k (C - 1)` block evaluations: `L` for early fusion and `C · L` for late
fusion.

## Choosing the fusion depth

The recipe fuses at `k = L/2`. For new data there is a check that needs no
labels and no training: the channels of a dataset are most aligned in the
middle blocks of the frozen backbone, close to the fusion depth that trains
best. See [`channel_alignment`](channel_alignment).

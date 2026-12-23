# Channel alignment (Sec. 5.4)

The alignment `A(l)` tells how similar the channels of a dataset are in the
frozen DINOv3 backbone after block `l`. Each channel goes separately through
the backbone, as a gray three-channel image. `A(l)` is the mean linear CKA
between the patch tokens of all channel pairs. It needs no labels and no
training.

In the paper, `A(l)` peaks in the middle of the network, close to the fusion
depth that trains best (Fig. 4). Thus it gives a starting point for the fusion
depth on new data.

## Use

From `experiments/`:

```python
from channel_alignment.alignment import channel_alignment

A = channel_alignment(images)   # (L + 1,), A[l] = alignment after block l
k = int(A[1:-1].argmax()) + 1   # a starting point for Encoder.fusion_depth
```

`images` is a sample of the dataset, `(N, C, H, W)` or `(N, C, D, H, W)`,
normalized as for training. All images run in one pass. Use a few dozen
images at least: linear CKA is biased towards 1 when the number of patches is
not much larger than the feature width.

The default backbone is DINOv3 ViT-L/16; `backbone="dino_base"` or
`"dino_small"` selects another one.

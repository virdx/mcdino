<h1 align="center">mcDINO</h1>

<p align="center">
  <b>Revisiting the Need for Domain-Specific Pretraining in Scientific Imaging</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.36713"><img src="https://img.shields.io/badge/arXiv-2612.36713-b31b1b.svg" alt="arXiv"></a>
  <a href="https://colab.research.google.com/github/virdx/mcdino/blob/main/examples/quickstart.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="https://github.com/virdx/mcdino/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/virdx/mcdino/main/assets/teaser.png" alt="mcDINO overview: (a) pretraining scale vs. channel flexibility, (b) early, mid and late fusion, (c) results on 16 benchmarks" width="900">
</p>

mcDINO adapts DINOv3 to multichannel scientific images, such as MRI
sequences, fluorescence stains or spectral bands, through **mid fusion**: the
first `k` transformer blocks process each channel separately, a single linear
layer merges the features, and the remaining blocks process the fused stream
jointly. One recipe covers any number of channels, 2D and 3D images, and both
classification and segmentation.

On 16 benchmarks in radiology, microscopy and remote sensing, mcDINO is
competitive with or better than domain foundation models and specialized
models trained from scratch (figure above, panel c).

<p align="center">
  <img src="https://raw.githubusercontent.com/virdx/mcdino/main/assets/method.png" alt="The mcDINO architecture" width="620">
</p>

## Installation

```bash
git clone https://github.com/virdx/mcdino
cd mcdino
pip install .
```

mcDINO needs Python 3.11 or later. The DINOv3 weights are not part of this
repository: accept the DINOv3 License on the
[model page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
and run `hf auth login` once, and the code downloads them.

## Usage

`config_from_sample` reads the number of channels, 2D or 3D, and the task
from one sample of your dataset:

```python
from mcdino import config_from_sample
from mcdino.train import evaluate, fit, predict

image, target = train_set[0]  # (C, H, W) or (C, D, H, W); class label or mask
config = config_from_sample(image, target, num_classes=5)
module = fit(config, train_set, val_set)

metrics = evaluate(module, test_set)
logits = predict(module, test_set)["logits"]  # "mask_segmentation" for masks
```

The default is the recipe of the paper, with ViT-L. For fast runs, for
example a first look at new data, `config_from_sample(..., turbo=True)` uses
the small ViT-S.

A dataset is any `torch.utils.data.Dataset` of `(image, target)` pairs. The
image is a float tensor with `H` and `W` as multiples of 16. The target is a
class index, a multi-label vector, or an integer mask with the spatial shape
of the image.

The [quickstart notebook](https://github.com/virdx/mcdino/blob/main/examples/quickstart.ipynb) runs this example on a
small synthetic dataset. For more detail:

- The dataset format, the metrics and the options of the training loop are
  in the docstring of [`mcdino/train.py`](https://github.com/virdx/mcdino/blob/main/src/mcdino/train.py).
- The training settings of the paper, the early, late and continuous fusion
  baselines, and a label-free check of the fusion depth for new data are in
  [`experiments/`](https://github.com/virdx/mcdino/tree/main/experiments), together with the code behind the results of
  the paper.

## Citation

If you use mcDINO in your research, please cite:

```bibtex
@article{juenger2026mcdino,
  title   = {{mcDINO}: Revisiting the Need for Domain-Specific Pretraining in Scientific Imaging},
  author  = {J{\"u}nger, Paul and Fonseca, Matilde and Karani, Neerav and Stammel, Moritz and Ungria Hirte, Alejandro and Schelb, Patrick and Murray, Jacob and Kohler, Jonas},
  journal = {arXiv preprint arXiv:2612.36713},
  year    = {2026}
}
```

## License

The mcDINO code is under the [Apache License 2.0](https://github.com/virdx/mcdino/blob/main/LICENSE). The DINOv3
weights are not part of it: they are under the DINOv3 License of Meta, see
[NOTICE](https://github.com/virdx/mcdino/blob/main/NOTICE).

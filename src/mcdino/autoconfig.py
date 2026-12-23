"""Self-configuration: the paper recipe for a dataset.

The recipe is the same for every dataset: DINOv3 ViT-L/16, mid fusion at
``k = L/2``, rank-8 LoRA, and a standard head. Only four facts about the data
change the config: the number of channels, 2D or 3D, the task, and the number
of classes. :func:`default_config` takes them as arguments;
:func:`config_from_sample` reads the first three from one sample.
"""

from collections.abc import Sequence
from typing import Literal

import torch

from mcdino.backbone import DINO_NUM_BLOCKS, DinoBackbone
from mcdino.config import ClsHead, Encoder, HeadConfig, McDINOConfig, UNetSegHead


def default_config(
    *,
    channels: int | Sequence[str],
    spatial_dims: Literal[2, 3],
    task: Literal["cls", "seg"],
    num_classes: int,
    backbone: DinoBackbone | None = None,
    turbo: bool = False,
) -> McDINOConfig:
    """The paper recipe for a dataset.

    Args:
        channels: number of channels, or their names in input order.
        spatial_dims: 2 for images ``(C, H, W)``, 3 for volumes ``(C, D, H, W)``.
        task: ``"cls"`` or ``"seg"``.
        num_classes: classification classes, or segmentation classes
            including background.
        backbone: DINOv3 variant; default ViT-L (``"dino_large"``), as in the
            paper. The fusion depth follows it (``k = L/2``).
        turbo: not the paper recipe. Use the smallest backbone, ViT-S
            (``"dino_small"``), for fast runs: a first look at new data, a
            test of a pipeline, a machine with a small GPU. All other
            settings stay those of the recipe.

    Output keys of the model: ``"logits"`` for classification,
    ``"mask_segmentation"`` for segmentation.
    """
    if turbo and backbone is not None:
        raise ValueError("turbo selects the backbone; give turbo or backbone.")
    backbone = backbone or ("dino_small" if turbo else "dino_large")
    names = (
        [f"ch{i}" for i in range(channels)]
        if isinstance(channels, int)
        else list(channels)
    )
    if len(names) < 2:
        raise ValueError(
            f"mcDINO fuses two or more channels; got {len(names)}. A "
            "single-channel dataset needs no fusion."
        )
    if spatial_dims not in (2, 3):
        raise ValueError(f"spatial_dims must be 2 or 3, got {spatial_dims!r}.")

    head: HeadConfig
    if task == "cls":
        # Attention pooling over the slices of a volume; a 2D image has none.
        pooling: Literal["attention", "mean"] = (
            "attention" if spatial_dims == 3 else "mean"
        )
        head = ClsHead(num_classes=num_classes, depth_pooling=pooling)
    elif task == "seg":
        head = UNetSegHead(num_classes=num_classes)
    else:
        raise ValueError(f"task must be 'cls' or 'seg', got {task!r}.")

    return McDINOConfig(
        channels=names,
        encoder=Encoder(backbone=backbone, fusion_depth=DINO_NUM_BLOCKS[backbone] // 2),
        tasks={task: head},
    )


def config_from_sample(
    image: torch.Tensor,
    target: torch.Tensor | int | float,
    *,
    num_classes: int,
    channels: Sequence[str] | None = None,
    backbone: DinoBackbone | None = None,
    turbo: bool = False,
) -> McDINOConfig:
    """The paper recipe, with the data facts read from one dataset sample.

    Args:
        image: one sample without a batch axis, ``(C, H, W)`` or
            ``(C, D, H, W)``.
        target: its label. A target whose trailing axes equal the spatial
            axes of ``image`` is a segmentation mask; any other target (a
            class index, a multi-label vector) is a classification label.
        num_classes: as in :func:`default_config`; one sample cannot tell it.
        channels: optional channel names; default ``ch0, ch1, ...``.
        backbone: as in :func:`default_config`.
        turbo: as in :func:`default_config`.
    """
    if image.ndim not in (3, 4):
        raise ValueError(
            "image must be (C, H, W) or (C, D, H, W) without a batch axis; got "
            f"shape {tuple(image.shape)}."
        )
    n_channels = image.shape[0]
    if channels is not None and len(channels) != n_channels:
        raise ValueError(
            f"got {len(channels)} channel names for an image with "
            f"{n_channels} channels."
        )
    spatial = tuple(image.shape[1:])
    target = torch.as_tensor(target)  # a class index can be a Python int
    is_mask = tuple(target.shape[-len(spatial) :]) == spatial
    return default_config(
        channels=list(channels) if channels is not None else n_channels,
        spatial_dims=2 if image.ndim == 3 else 3,
        task="seg" if is_mask else "cls",
        num_classes=num_classes,
        backbone=backbone,
        turbo=turbo,
    )

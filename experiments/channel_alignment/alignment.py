"""Channel alignment A(l) of Sec. 5.4 and Fig. 4.

Each channel of an image goes separately through the frozen DINOv3 backbone,
as a gray three-channel image. The alignment ``A(l)`` is the mean linear
centered kernel alignment (CKA; Kornblith et al., 2019) between the patch
tokens of all channel pairs after block ``l``. It peaks in the middle of the
network, close to the fusion depth that trains best, so it gives a label-free
starting point for the fusion depth on new data::

    A = channel_alignment(images)      # (L + 1,), A[l] = alignment after block l
    k = int(A[1:-1].argmax()) + 1      # a starting point for Encoder.fusion_depth

Index ``l`` is a fusion depth: ``A[k]`` compares exactly the tokens that mid
fusion at depth ``k`` merges. ``A[0]`` is the patch embedding output.

This module is not part of the ``mcdino`` package. It uses the backbone only,
through the Hugging Face interface.
"""

import torch

from mcdino import backbone as backbones
from mcdino.backbone import DinoBackbone


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Linear CKA between two representations ``(n, d1)`` and ``(n, d2)`` of
    the same ``n`` samples.

    A scalar in ``[0, 1]``. It is 1 when ``y`` is ``x`` up to an orthogonal
    transform and an isotropic scale, and it does not change under those.
    """
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(
            f"expected (n, d1) and (n, d2); got {tuple(x.shape)}, {tuple(y.shape)}."
        )
    x = x.double() - x.double().mean(dim=0, keepdim=True)
    y = y.double() - y.double().mean(dim=0, keepdim=True)
    # ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F), on the d x d side.
    cross = (y.T @ x).square().sum()
    norm_x = (x.T @ x).square().sum().sqrt()
    norm_y = (y.T @ y).square().sum().sqrt()
    return cross / (norm_x * norm_y).clamp_min(torch.finfo(torch.float64).tiny)


@torch.no_grad()
def channel_alignment(
    images: torch.Tensor, backbone: DinoBackbone = "dino_large"
) -> torch.Tensor:
    """Alignment ``A(l)`` of the channels of a dataset in the frozen backbone.

    Args:
        images: ``(N, C, H, W)`` or ``(N, C, D, H, W)``, normalized as for
            training; ``H`` and ``W`` are multiples of the patch size. All
            images run in one pass, so pass a sample of the dataset. Linear
            CKA is biased towards 1 when the number of samples (``N`` times
            the patches per image) is not much larger than the feature width,
            so use a few dozen images at least.
        backbone: the DINOv3 variant.

    Returns:
        ``(L + 1,)`` float tensor on the CPU.
    """
    if images.ndim == 5:  # the slices of a volume count as images
        images = images.transpose(1, 2).flatten(0, 1)
    if images.ndim != 4:
        raise ValueError(
            "images must be (N, C, H, W) or (N, C, D, H, W); got shape "
            f"{tuple(images.shape)}."
        )
    n, c, h, w = images.shape
    if c < 2:
        raise ValueError("channel alignment needs two or more channels.")

    model = backbones.build_dino_backbone(backbone).to(images.device).eval()
    gray = images.reshape(n * c, 1, h, w).expand(-1, 3, -1, -1)
    # L + 1 tensors (N*C, T, F): the patch embedding output, then each block.
    hidden = model(pixel_values=gray, output_hidden_states=True).hidden_states
    n_prefix = 1 + model.config.num_register_tokens

    pairs = [(i, j) for i in range(c) for j in range(i + 1, c)]
    curve = []
    for tokens in hidden:
        patches = tokens[:, n_prefix:, :].reshape(n, c, -1, tokens.shape[-1])
        per_channel = patches.transpose(0, 1).flatten(1, 2)  # (C, N * n_patches, F)
        values = [linear_cka(per_channel[i], per_channel[j]) for i, j in pairs]
        curve.append(torch.stack(values).mean())
    return torch.stack(curve).float().cpu()

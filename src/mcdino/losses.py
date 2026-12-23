"""The losses of the training loop.

Classification: cross-entropy, or binary cross-entropy for multi-label
targets. Segmentation: cross-entropy plus soft Dice, on the output of the
head and on its coarser deep-supervision outputs.
"""

from collections.abc import Mapping

import torch
import torch.nn.functional as F


def classification_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy for class indices; binary cross-entropy for a float
    multi-label target of the shape of ``logits``."""
    if target.is_floating_point():
        if target.shape != logits.shape:
            raise ValueError(
                f"a float (multi-label) target must have the shape of the logits "
                f"{tuple(logits.shape)}; got {tuple(target.shape)}."
            )
        return F.binary_cross_entropy_with_logits(logits, target)
    return F.cross_entropy(logits, target)


def segmentation_loss(
    logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-3
) -> torch.Tensor:
    """Cross-entropy plus soft Dice over the foreground classes.

    ``logits``: ``(B, K, *spatial)``. ``target``: integer mask ``(B, *spatial)``
    or ``(B, 1, *spatial)``.
    """
    if target.ndim == logits.ndim:
        target = target.squeeze(1)
    if target.shape != logits.shape[:1] + logits.shape[2:]:
        raise ValueError(
            f"mask {tuple(target.shape)} does not match logits {tuple(logits.shape)}."
        )
    target = target.long()
    ce = F.cross_entropy(logits, target)
    probs = logits.softmax(dim=1)
    onehot = F.one_hot(target, logits.shape[1]).movedim(-1, 1).to(probs.dtype)
    dims = tuple(range(2, logits.ndim))
    intersection = (probs * onehot).sum(dim=dims)
    denominator = probs.sum(dim=dims) + onehot.sum(dim=dims)
    dice = (2 * intersection + eps) / (denominator + eps)  # (B, K)
    return ce + 1 - dice[:, 1:].mean()


def deep_supervision_loss(
    outputs: Mapping[str, torch.Tensor], key: str, target: torch.Tensor
) -> torch.Tensor:
    """The segmentation loss of ``outputs[key]`` and of the coarser outputs
    ``"{key}_ds1"``, ``_ds2``, ... that the head gives in training mode, with
    the weights 1, 1/2, 1/4, ... (normalized). The mask is downsampled to
    each of them with nearest neighbours."""
    logits = [outputs[key]]
    while f"{key}_ds{len(logits)}" in outputs:
        logits.append(outputs[f"{key}_ds{len(logits)}"])
    if target.ndim == logits[0].ndim:
        target = target.squeeze(1)
    weights = [0.5**i for i in range(len(logits))]
    total = torch.zeros((), device=logits[0].device)
    for weight, out in zip(weights, logits):
        mask = target
        if out.shape[2:] != target.shape[1:]:
            mask = F.interpolate(target[:, None].float(), size=out.shape[2:])[:, 0]
        total = total + weight / sum(weights) * segmentation_loss(out.float(), mask)
    return total

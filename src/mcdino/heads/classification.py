"""Classification head: class token -> pooling over slices -> linear.

Optional, for a prediction per region of a label map (e.g. left and right
breast): attention pooling over the patch tokens of each region.
"""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttnMIL(nn.Module):
    """Gated attention pooling (Ilse et al., 2018): ``(N, T, F) -> (N, F)``.

    ``mask`` ``(N, T)`` bool selects the items to pool; a row without any
    selected item pools to zero.
    """

    def __init__(self, in_ch: int, hidden: int) -> None:
        super().__init__()
        self.V = nn.Linear(in_ch, hidden)
        self.U = nn.Linear(in_ch, hidden)
        self.w = nn.Linear(hidden, 1, bias=False)

    def forward(
        self, h: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        scores = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        if mask is None:
            return (torch.softmax(scores, dim=1).unsqueeze(-1) * h).sum(dim=1)
        any_kept = mask.any(dim=1, keepdim=True)
        scores = scores.masked_fill(~(mask | ~any_kept), float("-inf"))
        pooled = (torch.softmax(scores, dim=1).unsqueeze(-1) * h).sum(dim=1)
        return torch.where(any_kept, pooled, torch.zeros_like(pooled))


def region_token_mask(
    region_mask: torch.Tensor, patch_size: int, num_regions: int
) -> torch.Tensor:
    """Which patches belong to which region.

    ``region_mask``: integer labels ``(B, D, H, W)``, 0 = no region,
    ``1..num_regions``. Returns bool ``(B, D, R, n_patches)``: a patch belongs
    to a region if one of its pixels has the label of the region.
    """
    B, D = region_mask.shape[:2]
    labels = torch.arange(1, num_regions + 1, device=region_mask.device)
    hit = region_mask.unsqueeze(2) == labels.view(1, 1, -1, 1, 1)  # (B, D, R, H, W)
    patches = F.max_pool2d(hit.flatten(0, 1).float(), patch_size) > 0
    return patches.reshape(B, D, num_regions, -1)


class ClsHeadModule(nn.Module):
    """A linear layer on the class token.

    The backbone sees each slice of a volume as a 2D image, so there is one
    class token per slice. ``depth_pooling="attention"`` combines them with
    attention pooling; ``"mean"`` takes their mean, which for a 2D image
    (depth 1) only drops the axis. If the encoder did not fuse the modalities
    (``k = None``), their tokens are averaged.

    With ``num_regions``, the head does not use the class token: it pools the
    patch tokens of each region of the ``region_mask`` input, over all slices,
    with one shared attention pooling, and returns logits ``(B, R, classes)``.

    With ``num_outputs``, the head makes ``num_outputs`` many predictions from the class
    token and returns logits ``(B, num_outputs, classes)``.

    ``mlp_hidden`` replaces the linear layer with ``Linear - SiLU - Dropout -
    Linear``.
    """

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        output_key: str,
        depth_pooling: Literal["attention", "mean"],
        pooling_hidden: int,
        *,
        dropout: float = 0.0,
        mlp_hidden: int | None = None,
        num_regions: int | None = None,
        num_outputs: int | None = None,
        n_prefix: int = 0,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.output_key = output_key
        self.num_regions = num_regions
        self.num_outputs = num_outputs
        out_dim = num_classes * (num_outputs or 1)
        self.n_prefix = n_prefix
        self.patch_size = patch_size
        self.pool = (
            GatedAttnMIL(feat_dim, pooling_hidden)
            if depth_pooling == "attention" or num_regions is not None
            else None
        )
        self.classifier: nn.Module
        if mlp_hidden is None:
            self.classifier = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(feat_dim, out_dim)
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(feat_dim, mlp_hidden),
                nn.SiLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, out_dim),
            )

    def forward(
        self,
        tokens: torch.Tensor,
        grid_hw: tuple[int, int] | None = None,
        volume: torch.Tensor | None = None,
        region_mask: torch.Tensor | None = None,
        taps: dict[int, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if tokens.ndim != 5:
            raise ValueError(
                f"ClsHead expects (B, D, M, T, F); got shape {tuple(tokens.shape)}."
            )
        if self.num_regions is None:
            cls = tokens[..., 0, :].mean(dim=2)  # (B, D, F)
            pooled = self.pool(cls) if self.pool is not None else cls.mean(dim=1)
        else:
            patches = tokens[..., self.n_prefix :, :].mean(dim=2)  # (B, D, N, F)
            pooled = self._pool_regions(patches, region_mask)
        logits = self.classifier(pooled)
        if self.num_outputs is not None:
            logits = logits.unflatten(-1, (self.num_outputs, -1))
        return {self.output_key: logits}

    def _pool_regions(
        self, patches: torch.Tensor, region_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """``(B, D, n_patches, F)`` -> ``(B, R, F)``."""
        assert self.pool is not None and self.num_regions is not None
        if region_mask is None:
            raise ValueError("A head with num_regions needs the region_mask input.")
        B, D, N, feat = patches.shape
        keep = region_token_mask(region_mask, self.patch_size, self.num_regions)
        if keep.shape != (B, D, self.num_regions, N):
            raise ValueError(
                f"region_mask {tuple(region_mask.shape)} does not match the "
                f"{N} patch tokens per slice."
            )
        flat = patches.reshape(B, D * N, feat)
        keep = keep.transpose(1, 2).reshape(B, self.num_regions, D * N)
        return torch.stack(
            [self.pool(flat, keep[:, r]) for r in range(self.num_regions)], dim=1
        )

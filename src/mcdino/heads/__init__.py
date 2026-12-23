"""Task heads. The configs are in ``mcdino.config``.

A head is a module with ``forward(tokens, grid_hw, volume, region_mask, taps)``
that returns a dict of outputs: ``tokens`` is the encoder output
``(B, D, M, T, F)``, ``grid_hw`` the patch grid ``(H_p, W_p)``, ``volume`` the
raw model input, ``region_mask`` the optional region labels ``(B, D, H, W)``,
and ``taps`` the tokens of the ViT blocks named by its ``tap_layers``.
"""

from mcdino.heads.classification import ClsHeadModule
from mcdino.heads.segmentation import SegHeadModule

__all__ = ["ClsHeadModule", "SegHeadModule"]

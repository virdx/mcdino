"""The fusion layer F_W at depth k: M per-modality token streams -> one.

To add a fusion layer: a module here that maps ``(N, M, T, F)`` to
``(N, T, F)``, and a config class with a new ``kind`` and a ``build`` method
in ``mcdino/config.py``, added to the ``Fusion`` union.
"""

import torch
import torch.nn as nn


class ConcatLinearFusion(nn.Module):
    """Concatenate the M tokens of each position and project back to F:
    ``F_W(z_1, ..., z_M)_p = W [z_1,p; ...; z_M,p]``, one ``W`` for all
    positions.

    ``W_0 = 1/M [I, ..., I]``, no bias: the layer starts as the mean
    over the modalities, so the joint blocks get tokens they know.
    """

    def __init__(self, feature_dim: int, n_modalities: int) -> None:
        super().__init__()
        self.n_modalities = n_modalities
        self.proj = nn.Linear(n_modalities * feature_dim, feature_dim, bias=False)
        with torch.no_grad():
            eye = torch.eye(feature_dim) / n_modalities
            self.proj.weight.copy_(eye.repeat(1, n_modalities))

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        N, M, T, F = streams.shape
        if M != self.n_modalities:
            raise ValueError(f"Expected M={self.n_modalities}, got {M}.")
        return self.proj(streams.permute(0, 2, 1, 3).reshape(N, T, M * F))

"""The mcDINO encoder: one shared DINOv3 backbone and a fusion depth ``k``
(``Encoder.fusion_depth``).

Eq. (1) of the paper: ``f_k(x_1, ..., x_C) = B_{k+1:L}(F_W(z_1, ..., z_C))``
with ``z_c = B_{1:k}(E(x_c))``. Each channel is repeated to three channels, so
the pretrained patch embedding ``E`` applies as is.

``k`` selects the model:

- ``0 < k < L``: mid fusion. Blocks 1..k run per modality (folded into the
  batch, shared weights), ``F_W`` merges the streams, blocks k+1..L run once.
- ``k = L``: late fusion. All blocks run per modality, then ``F_W``.
- ``k = 0``: early fusion. The modalities are the input channels of the patch
  embedding. With M = 3 it is the pretrained one; with M != 3 it is a randomly
  initialized one that must be trained.
- ``k = None``: no fusion in the encoder. The M streams are returned; with
  ``continuous_fusion`` they run as one joint sequence instead (continuous fusion).

The output is always ``(B, D, M_out, T, F)``: prefix tokens (class token at
index 0, then the register tokens) followed by the patch tokens.
"""

from functools import cached_property
from typing import Any, cast

import torch
import torch.nn as nn

# The module, not the function, is imported so that the tests can replace
# ``build_dino_backbone``.
from mcdino import backbone as _backbone_module
from mcdino.backbone import apply_finetune
from mcdino.config import Encoder


class ContinuousFusion(nn.Module):
    """Continuous fusion: joins the per-modality streams into one sequence
    ``[prefix | patches of modality 0 | ... | patches of modality M-1]``, on
    which the backbone blocks then run.

    The prefix (class and register tokens) is that of modality 0. A learned
    embedding per modality is added to the patch tokens, and the rotary
    position tables are repeated so that each modality keeps its positions.
    The sequence is M times longer, so attention costs grow quadratically
    with M.
    """

    def __init__(self, n_modalities: int, dim: int, n_prefix: int) -> None:
        super().__init__()
        self.n_prefix = n_prefix
        embedding = torch.empty(n_modalities, 1, dim)
        nn.init.trunc_normal_(embedding, std=0.02)
        self.modality_embedding = nn.Parameter(embedding)

    def forward(
        self, streams: torch.Tensor, pos: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """``streams``: ``(N, M, n_prefix + n_patches, F)``; ``pos``: rotary
        ``(cos, sin)`` of one modality. Returns the joint sequence
        ``(N, n_prefix + M * n_patches, F)`` and its position tables."""
        N, M, _, F = streams.shape
        prefix = streams[:, 0, : self.n_prefix, :]
        patches = streams[:, :, self.n_prefix :, :] + self.modality_embedding
        joint = torch.cat([prefix, patches.reshape(N, -1, F)], dim=1)
        cos, sin = pos
        return joint, (cos.repeat(M, 1), sin.repeat(M, 1))


class McDINOEncoder(nn.Module):
    """See the module docstring.

    Attributes for the heads: ``feat_dim`` (F), ``patch_size``,
    ``base_prefix_len`` (number of prefix tokens), ``n_modalities`` (M) and
    ``n_modalities_out`` (M when ``k = None`` without continuous fusion, else 1).
    """

    def __init__(self, cfg: Encoder, channels: list[str]) -> None:
        super().__init__()
        self.n_modalities = len(channels)
        self.fusion_depth = cfg.fusion_depth
        self.n_modalities_out = (
            self.n_modalities
            if cfg.fusion_depth is None and not cfg.continuous_fusion
            else 1
        )

        backbone = _backbone_module.build_dino_backbone(
            cfg.backbone, in_channels=self.n_modalities if cfg.fusion_depth == 0 else 3
        )
        self._backbone = apply_finetune(cfg.finetune, backbone)
        self.feat_dim: int = self._dino.config.hidden_size
        self.patch_size: int = self._dino.config.patch_size
        self.num_transformer_layers = len(self._blocks)
        self.base_prefix_len = 1 + self._dino.config.num_register_tokens

        self.fusion: nn.Module | None = None
        if cfg.fusion_depth is not None and cfg.fusion_depth > 0:
            self.fusion = cfg.fusion.build(self.feat_dim, self.n_modalities)
        self.continuous_fusion: ContinuousFusion | None = None
        if cfg.continuous_fusion:
            self.continuous_fusion = ContinuousFusion(
                self.n_modalities, self.feat_dim, self.base_prefix_len
            )

    @cached_property
    def _dino(self) -> Any:
        """The ``DINOv3ViTModel``, without the PEFT wrapper.

        A cached property and not an attribute, so that the module is not
        registered a second time (its parameters are under ``_backbone``).
        """
        module: Any = self._backbone
        return module.base_model.model if hasattr(module, "peft_config") else module

    @cached_property
    def _blocks(self) -> nn.ModuleList:
        """The transformer blocks."""
        return cast(nn.ModuleList, self._dino.model.layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)[0]

    def encode(
        self, x: torch.Tensor, tap_layers: tuple[int, ...] = ()
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """``(B, C, D, H, W)`` -> ``(B, D, M_out, T, F)``; every slice is a 2D
        image for the backbone.

        Also returns the tokens after the blocks ``tap_layers`` (1 to L - 1),
        before the final norm, as ``(B, D, M, T, F)``: one stream per modality
        before the fusion, one stream (the output of ``F_W`` for block k) from
        the fusion on.

        ``T`` is ``base_prefix_len + n_patches``; with continuous fusion the patch
        tokens of all modalities follow each other, ``M * n_patches``.
        """
        B, C, D, H, W = x.shape
        if C != self.n_modalities:
            raise ValueError(f"expected {self.n_modalities} channels, got {C}.")
        if H % self.patch_size or W % self.patch_size:
            raise ValueError(
                f"H and W must be multiples of the patch size {self.patch_size}; "
                f"got ({H}, {W})."
            )
        L = self.num_transformer_layers
        taps: dict[int, Any] = dict.fromkeys(tap_layers)  # filled by _run_layers
        if taps and self.continuous_fusion is not None:
            raise ValueError("Taps are not available together with continuous fusion.")
        xr = x.transpose(1, 2).reshape(B * D, C, H, W)
        pos = self._dino.rotary_emb(xr)  # rotary (cos, sin) of one image

        if self.fusion_depth == 0:
            tokens = self._run_layers(self._dino.embeddings(xr), pos, 0, L, taps)
        elif self.continuous_fusion is not None:
            joint, pos_joint = self.continuous_fusion(
                self._patch_embed_batched(xr), pos
            )
            tokens = self._run_layers(joint, pos_joint, 0, L)
        else:
            streams = self._patch_embed_batched(xr)  # (B*D, M, T, F)
            k = L if self.fusion_depth is None else self.fusion_depth
            tokens = self._run_layers(streams.flatten(0, 1), pos, 0, k, taps)
            tokens = tokens.reshape(streams.shape)
            if self.fusion is not None:
                tokens = self.fusion(tokens)
                if k in taps:
                    taps[k] = tokens
                tokens = self._run_layers(tokens, pos, k, L, taps)

        tokens = self._dino.norm(tokens)
        shape = (B, D, -1, tokens.shape[-2], self.feat_dim)
        return tokens.reshape(B, D, self.n_modalities_out, -1, self.feat_dim), {
            layer: tap.reshape(shape) for layer, tap in taps.items()
        }

    def _run_layers(
        self,
        x: torch.Tensor,
        pos: tuple[torch.Tensor, torch.Tensor],
        start: int,
        stop: int,
        taps: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run the blocks ``[start, stop)`` on ``(N, T, F)``; put the output of
        the blocks that are keys of ``taps`` (counted from 1) into it."""
        for i in range(start, stop):
            x = self._blocks[i](x, position_embeddings=pos)
            if taps is not None and i + 1 in taps:
                taps[i + 1] = x
        return x

    def _patch_embed_batched(self, xr: torch.Tensor) -> torch.Tensor:
        """``(N, M, H, W)`` -> ``(N, M, T, F)``: each modality as a gray
        three-channel image through the pretrained patch embedding."""
        N, M, H, W = xr.shape
        gray = xr.reshape(N * M, 1, H, W).expand(-1, 3, -1, -1)
        return self._dino.embeddings(gray).unflatten(0, (N, M))

"""Segmentation head: a U-Net-style decoder on the ViT tokens.

After the dense-prediction recipe of DINOv3: the decoder upsamples the final
patch tokens and also reads the tokens of intermediate ViT blocks. Because
16 x 16 patches are too coarse for fine boundaries, a convolutional encoder
on the raw input adds spatial detail at each resolution (Chen et al., 2022).

Levels, fine to coarse: level ``l`` has the resolution ``H / 2^l``; the last
level is the patch grid. All convolutions are 3D and keep the depth, so the
slices of a volume are decoded jointly; a 2D image is a volume of depth 1.
"""

import torch
import torch.nn as nn

IN_PLANE = (1, 2, 2)  # kernel and stride of every down- and upsampling


def group_norm(channels: int, num_groups: int = 32) -> nn.GroupNorm:
    """GroupNorm with at most ``num_groups`` groups: the largest number that
    divides ``channels``."""
    groups = min(num_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _norm(kind: str, channels: int) -> nn.Module:
    if kind == "group":
        return group_norm(channels)
    return nn.InstanceNorm3d(channels, affine=True)


class ResBlock3d(nn.Module):
    """3D residual block: two 3x3x3 convolutions with norm and SiLU."""

    def __init__(self, channels: int, dropout: float = 0.0, norm: str = "instance"):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            _norm(norm, channels),
            nn.SiLU(inplace=True),
            nn.Dropout3d(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            _norm(norm, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


def _res_stack(channels: int, n_blocks: int, dropout: float) -> nn.Module:
    if n_blocks == 1:
        return ResBlock3d(channels, dropout)
    return nn.Sequential(*[ResBlock3d(channels, dropout) for _ in range(n_blocks)])


def _conv_down(c_in: int, c_out: int, stride: tuple[int, int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.InstanceNorm3d(c_out, affine=True),
        nn.SiLU(inplace=True),
    )


class SkipEncoder(nn.Module):
    """Residual CNN on the raw input: one feature map per level, fine to
    coarse, ``(B, channels[l], D, H / 2^l, W / 2^l)``."""

    def __init__(
        self,
        in_channels: int,
        channels: tuple[int, ...],
        blocks: tuple[int, ...],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = tuple(channels)
        self.full_res = _conv_down(in_channels, channels[0], (1, 1, 1))
        self.full_res_block = _res_stack(channels[0], blocks[0], dropout)
        self.stem = _conv_down(channels[0], channels[1], IN_PLANE)
        self.stages = nn.ModuleList(
            _conv_down(c_in, c_out, IN_PLANE)
            for c_in, c_out in zip(channels[1:], channels[2:])
        )
        self.res_blocks = nn.ModuleList(
            _res_stack(c, n, dropout) for c, n in zip(channels[1:], blocks[1:])
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.full_res_block(self.full_res(x))
        features = [x]
        for down, res in zip([self.stem, *self.stages], self.res_blocks):
            x = res(down(x))
            features.append(x)
        return features


class _Deconv(nn.Module):
    """One 2x in-plane upsampling: transposed convolution, 3x3x3, norm, SiLU."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose3d(c_in, c_out, kernel_size=IN_PLANE, stride=IN_PLANE),
            nn.Conv3d(c_out, c_out, 3, padding=1, bias=False),
            nn.InstanceNorm3d(c_out, affine=True),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ViTSkips(nn.Module):
    """Lifts the tokens of intermediate ViT blocks to decoder levels.

    Tap ``i`` is upsampled ``upsample_counts[i]`` times from the patch grid to
    ``channels[i]`` channels, so a shallow tap enters at a fine level. A tap
    from before the fusion has one token stream per modality; a 1x1x1
    convolution on their concatenation reduces them to one.
    """

    def __init__(
        self,
        embed_dim: int,
        num_streams: int,
        upsample_counts: list[int],
        channels: tuple[int, ...],
        pre_fusion: list[bool],
    ) -> None:
        super().__init__()
        self.reducers = nn.ModuleDict(
            {
                str(i): nn.Conv3d(embed_dim * num_streams, embed_dim, 1, bias=False)
                for i, pre in enumerate(pre_fusion)
                if pre
            }
        )
        self.stacks = nn.ModuleList()
        for n_up, out in zip(upsample_counts, channels):
            # widths halve on the way up and end at ``out``
            widths = [embed_dim] + [out * 2 ** (n_up - 1 - s) for s in range(n_up)]
            self.stacks.append(
                nn.Sequential(*[_Deconv(a, b) for a, b in zip(widths, widths[1:])])
            )

    def forward(self, taps: list[torch.Tensor]) -> list[torch.Tensor]:
        """Each tap: ``(B, M * F, D, H_p, W_p)``, M = 1 after the fusion."""
        out = []
        for i, (tap, stack) in enumerate(zip(taps, self.stacks)):
            if str(i) in self.reducers:
                tap = self.reducers[str(i)](tap)
            out.append(stack(tap))
        return out


class UNetDecoder(nn.Module):
    """From the patch grid to full resolution in 2x stages, with a skip at
    every level, and one classifier per stage for deep supervision.

    ``skip_channels``: widths of the skips, fine to coarse; the last one is at
    the patch grid and is fused at the bottleneck.
    """

    def __init__(
        self,
        vit_channels: int,
        skip_channels: list[int],
        num_classes: int,
        bottleneck_channels: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        bc = bottleneck_channels
        self.vit_project = nn.Sequential(
            nn.Conv3d(vit_channels, bc, 1, bias=False),
            group_norm(bc),
            nn.SiLU(inplace=True),
        )
        self.bottleneck_fuse = nn.Conv3d(bc + skip_channels[-1], bc, 1, bias=False)
        self.bottleneck_res = ResBlock3d(bc, dropout, norm="group")

        # Stage i has the width of the skip one level coarser than the one it
        # fuses, as in the runs of the paper.
        coarse_to_fine = skip_channels[::-1]
        self.up_blocks = nn.ModuleList()
        self.skip_fuse = nn.ModuleList()
        self.res_blocks = nn.ModuleList()
        width = bc
        for out, skip in zip(coarse_to_fine, coarse_to_fine[1:]):
            self.up_blocks.append(
                nn.ConvTranspose3d(
                    width, out, kernel_size=IN_PLANE, stride=IN_PLANE, bias=False
                )
            )
            self.skip_fuse.append(nn.Conv3d(out + skip, out, 1, bias=False))
            self.res_blocks.append(ResBlock3d(out, dropout, norm="group"))
            width = out
        self.dropout = nn.Dropout3d(p=dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Conv3d(width, num_classes, 1)
        self.ds_classifiers = nn.ModuleList(
            nn.Conv3d(c, num_classes, 1)
            for c in coarse_to_fine[: len(self.up_blocks) - 1]
        )

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> list[torch.Tensor]:
        """``x``: ``(B, F, D, H_p, W_p)``. Returns the logits at full
        resolution, then those of the coarser stages, fine to coarse."""
        x = self.bottleneck_fuse(torch.cat([self.vit_project(x), skips[-1]], dim=1))
        x = self.bottleneck_res(x)
        coarse = []
        for i, (up, fuse, res) in enumerate(
            zip(self.up_blocks, self.skip_fuse, self.res_blocks)
        ):
            x = res(fuse(torch.cat([up(x), skips[-2 - i]], dim=1)))
            if i < len(self.ds_classifiers):
                coarse.append(self.ds_classifiers[i](x))
        return [self.classifier(self.dropout(x)), *coarse[::-1]]


class SegHeadModule(nn.Module):
    """Decodes the fused encoder tokens ``(B, D, 1, T, F)`` to logits
    ``(B, K, D, H, W)``, with the skip encoder on the input volume and the ViT
    skips from the blocks ``tap_layers``.

    In training mode the output also has the logits of the coarser decoder
    stages, ``"{output_key}_ds1"``, ``_ds2``, ..., for deep supervision.
    """

    def __init__(
        self,
        *,
        feat_dim: int,
        num_classes: int,
        output_key: str,
        n_prefix: int,
        in_channels: int,
        tap_layers: tuple[int, ...],
        pre_fusion: list[bool],
        skip_channels: tuple[int, ...],
        skip_blocks: tuple[int, ...],
        vit_skip_channels: tuple[int, ...],
        bottleneck_channels: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.output_key = output_key
        self.n_prefix = n_prefix
        self.tap_layers = tuple(tap_layers)
        n_levels, n_taps = len(skip_channels), len(tap_layers)
        if n_taps > n_levels - 2 or n_taps != len(vit_skip_channels):
            raise ValueError(
                f"{n_taps} ViT skips need as many vit_skip_channels and at most "
                f"{n_levels - 2} of the {n_levels} levels (not the finest, not "
                "the patch grid)."
            )
        # The taps take the levels just above the patch grid, shallowest
        # block at the finest of them.
        self.tap_levels = list(range(n_levels - 1 - n_taps, n_levels - 1))
        self.cnn = SkipEncoder(in_channels, skip_channels, skip_blocks, dropout)
        # One norm per tap; McDINO starts them from the final norm of the backbone.
        self.tap_norms = nn.ModuleList(nn.LayerNorm(feat_dim) for _ in tap_layers)
        self.vit_skips = ViTSkips(
            feat_dim,
            in_channels,
            [n_levels - 1 - level for level in self.tap_levels],
            vit_skip_channels,
            pre_fusion,
        )
        widths = list(skip_channels)
        for level, extra in zip(self.tap_levels, vit_skip_channels):
            widths[level] += extra
        self.decoder = UNetDecoder(
            feat_dim, widths, num_classes, bottleneck_channels, dropout
        )

    def _grid(self, tokens: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        """``(B, D, M, T, F)`` -> ``(B, M * F, D, H_p, W_p)``, without the
        prefix tokens."""
        B, D, M, T, F = tokens.shape
        if T - self.n_prefix != grid_hw[0] * grid_hw[1]:
            raise ValueError(
                f"Seg head expected {grid_hw[0] * grid_hw[1]} patch tokens for "
                f"the grid {grid_hw}; got {T - self.n_prefix}."
            )
        patches = tokens[:, :, :, self.n_prefix :, :].reshape(B, D, M, *grid_hw, F)
        return patches.permute(0, 2, 5, 1, 3, 4).reshape(B, M * F, D, *grid_hw)

    def forward(
        self,
        tokens: torch.Tensor,
        grid_hw: tuple[int, int] | None = None,
        volume: torch.Tensor | None = None,
        region_mask: torch.Tensor | None = None,
        taps: dict[int, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if grid_hw is None or volume is None or taps is None:
            raise ValueError(
                "Seg head needs the patch grid, the input volume and the ViT taps."
            )
        if tokens.ndim != 5 or tokens.shape[2] != 1:
            raise ValueError(
                "Seg head expects fused tokens (B, D, 1, T, F); got shape "
                f"{tuple(tokens.shape)}."
            )
        skips = self.cnn(volume)
        maps = self.vit_skips(
            [
                self._grid(norm(taps[layer]), grid_hw)
                for layer, norm in zip(self.tap_layers, self.tap_norms)
            ]
        )
        for level, extra in zip(self.tap_levels, maps):
            skips[level] = torch.cat([skips[level], extra], dim=1)
        logits, *coarse = self.decoder(self._grid(tokens, grid_hw), skips)
        out = {self.output_key: logits}
        if self.training:
            out |= {f"{self.output_key}_ds{i + 1}": c for i, c in enumerate(coarse)}
        return out

"""The mcDINO model: encoder, then one or more task heads."""

import torch
import torch.nn as nn

from mcdino.config import McDINOConfig, TaskBuildContext
from mcdino.encoder import McDINOEncoder


class McDINO(nn.Module):
    """``McDINOEncoder`` followed by the configured task heads.

    The input is ``(B, C, D, H, W)`` or, for 2D images, ``(B, C, H, W)``, with
    one channel per modality in the order of ``cfg.channels``. The output is
    a dict with the outputs of all heads.

    ``region_mask`` is for heads that predict per region (``ClsHead`` with
    ``num_regions``): integer labels with the spatial shape of the input, 0 for
    no region; a channel axis of size 1 is accepted.
    """

    def __init__(self, cfg: McDINOConfig) -> None:
        super().__init__()
        # ``model_copy(update=...)`` does not run the checks of the configs.
        cfg = McDINOConfig.model_validate(cfg.model_dump())
        self.encoder = McDINOEncoder(cfg.encoder, cfg.channels)
        ctx = TaskBuildContext(
            patch_size=self.encoder.patch_size,
            n_prefix=self.encoder.base_prefix_len,
            num_input_channels=len(cfg.channels),
            num_blocks=self.encoder.num_transformer_layers,
            fusion_depth=cfg.encoder.fusion_depth,
        )
        self.tasks = nn.ModuleDict(
            {
                name: head.build(self.encoder.feat_dim, ctx)
                for name, head in cfg.tasks.items()
            }
        )
        # ViT blocks whose tokens a head reads (the segmentation head). Their
        # norms start as copies of the final norm of the backbone.
        layers: set[int] = set()
        for head in self.tasks.values():
            layers.update(getattr(head, "tap_layers", ()))
            for norm in getattr(head, "tap_norms", ()):
                norm.load_state_dict(self.encoder._dino.norm.state_dict())
        self.tap_layers = tuple(sorted(layers))

    def forward(
        self, x: torch.Tensor, region_mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        if x.ndim not in (4, 5):
            raise ValueError(
                "McDINO expects (B, C, D, H, W) or (B, C, H, W); got shape "
                f"{tuple(x.shape)}."
            )
        # A 2D image runs as a volume of depth 1.
        is_2d = x.ndim == 4
        if region_mask is not None and region_mask.ndim == x.ndim:
            region_mask = region_mask.squeeze(1)
        if is_2d:
            x = x.unsqueeze(2)
            region_mask = None if region_mask is None else region_mask.unsqueeze(1)
        patch_size = self.encoder.patch_size
        grid_hw = (x.shape[-2] // patch_size, x.shape[-1] // patch_size)

        tokens, taps = self.encoder.encode(x, self.tap_layers)
        result: dict[str, torch.Tensor] = {}
        for head in self.tasks.values():
            result.update(
                head(
                    tokens,
                    grid_hw=grid_hw,
                    volume=x,
                    region_mask=region_mask,
                    taps=taps,
                )
            )
        if is_2d:  # drop the depth axis of dense outputs (B, K, 1, H, W)
            result = {
                key: out.squeeze(2) if out.ndim == 5 else out
                for key, out in result.items()
            }
        return result

"""The mcDINO configs: what a model is built from, and the settings of the
training loop (:class:`TrainConfig`).

A model is an :class:`Encoder` and one or more task heads. The defaults are
the paper recipe; :func:`mcdino.default_config` fills in what depends on the
dataset.

Extension points. Variants are told apart by a ``kind`` field. To add a
fusion layer or a head, add a config class here with a new ``kind`` and a
``build`` method that returns the module, and add it to the union (``Fusion``
or ``HeadConfig``).
"""

from typing import Annotated, Literal, Self

import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mcdino.backbone import DINO_NUM_BLOCKS, DinoBackbone
from mcdino.fusion import ConcatLinearFusion
from mcdino.heads.classification import ClsHeadModule
from mcdino.heads.segmentation import SegHeadModule


class ConfigBase(BaseModel):
    """Immutable config that rejects unknown keys. Change a field with
    ``model_copy(update=...)``."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# ------------------------------------------------------------------- encoder


class Frozen(ConfigBase):
    """Frozen backbone (linear probing)."""

    kind: Literal["frozen"] = "frozen"
    # Required for early fusion with C != 3, where the patch embedding is new.
    train_patch_embed: bool = False


class LoRA(ConfigBase):
    """LoRA adapters on the frozen backbone, shared by all modalities.

    The defaults are the paper recipe: rank 8, alpha 16, on the attention
    (q, k, v) and MLP projections of all blocks. This is 3.1M parameters for
    ViT-L.
    """

    kind: Literal["lora"] = "lora"
    r: int = 8
    lora_alpha: int = 16
    target_modules: list[str] = Field(
        default_factory=lambda: ["k_proj", "q_proj", "v_proj", "up_proj", "down_proj"]
    )
    lora_dropout: float = 0.0
    train_patch_embed: bool = False


Finetune = Annotated[Frozen | LoRA, Field(discriminator="kind")]


class ConcatLinear(ConfigBase):
    """The fusion layer of the paper: concatenate the tokens of all modalities
    at each position and project back to the feature width. It starts as the
    mean over the modalities."""

    def build(self, feat_dim: int, n_modalities: int) -> nn.Module:
        return ConcatLinearFusion(feat_dim, n_modalities)


# One variant today. With a second one, this becomes a union discriminated by
# ``kind``, like ``Finetune``.
Fusion = ConcatLinear


class Encoder(ConfigBase):
    """The encoder. The defaults are the paper recipe, except ``fusion_depth``."""

    backbone: DinoBackbone = "dino_large"
    # Fusion depth k: 0 = early fusion, 0 < k < L = mid fusion, L = late fusion,
    # None = no fusion in the encoder. The recipe is L/2, which depends on the
    # backbone, so there is no default; ``default_config`` sets it.
    fusion_depth: int | None
    # The fusion layer at depth k. Not used for k = 0 and k = None.
    fusion: Fusion = Field(default_factory=ConcatLinear)
    finetune: Finetune = Field(default_factory=LoRA)
    # Continuous fusion, a comparison arm of the paper: the tokens of all
    # modalities attend to each other in every block. Needs k = None.
    continuous_fusion: bool = False

    @model_validator(mode="after")
    def _check_the_fusion_depth(self) -> Self:
        L, k = DINO_NUM_BLOCKS[self.backbone], self.fusion_depth
        if k is not None and not 0 <= k <= L:
            raise ValueError(
                f"fusion_depth={k} out of range for backbone={self.backbone!r} (L={L})"
            )
        if self.continuous_fusion and k is not None:
            raise ValueError(
                "Continuous fusion runs all blocks on the joint sequence; set "
                "fusion_depth=None."
            )
        return self


# --------------------------------------------------------------------- heads


class TaskBuildContext(ConfigBase):
    """What the encoder tells the ``build`` method of a head."""

    patch_size: int
    # Number of prefix tokens (class + register) before the patch tokens.
    n_prefix: int
    # Number of channels of the model input.
    num_input_channels: int
    # Number of transformer blocks L, and the fusion depth k of the encoder.
    num_blocks: int
    fusion_depth: int | None


class ClsHead(ConfigBase):
    """Classification: a linear layer on the class token, written to
    ``output_key``.

    ``depth_pooling`` combines the class tokens of the slices of a volume:
    ``"attention"`` (the recipe for 3D images) or ``"mean"`` (for 2D images,
    where it only drops the depth axis).

    Options that are not part of the recipe:

    - ``num_regions``: one prediction per region of a label map that the model
      takes as ``region_mask`` (e.g. 2 for the left and the right breast). The
      head then pools the patch tokens of each region and returns
      ``(B, num_regions, num_classes)``.
    - ``num_outputs``: make multiple predictions from the class token, logits
      ``(B, num_outputs, num_classes)``.
    - ``dropout`` before the last linear layer.
    - ``mlp_hidden``: a two-layer MLP of this width in place of the linear
      layer.
    """

    kind: Literal["cls"] = "cls"
    output_key: str = "logits"
    num_classes: int
    depth_pooling: Literal["attention", "mean"] = "attention"
    pooling_hidden: int = 128
    num_regions: int | None = Field(default=None, ge=1)
    num_outputs: int | None = Field(default=None, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    mlp_hidden: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check_one_kind_of_multiple_predictions(self) -> Self:
        if self.num_regions is not None and self.num_outputs is not None:
            raise ValueError("set num_regions or num_outputs, not both.")
        return self

    def output_keys(self) -> tuple[str, ...]:
        return (self.output_key,)

    def build(self, feat_dim: int, ctx: TaskBuildContext) -> nn.Module:
        return ClsHeadModule(
            feat_dim,
            self.num_classes,
            self.output_key,
            self.depth_pooling,
            self.pooling_hidden,
            dropout=self.dropout,
            mlp_hidden=self.mlp_hidden,
            num_regions=self.num_regions,
            num_outputs=self.num_outputs,
            n_prefix=ctx.n_prefix,
            patch_size=ctx.patch_size,
        )


class UNetSegHead(ConfigBase):
    """Segmentation: a U-Net-style decoder on the patch tokens, with a
    convolutional encoder of the raw input for spatial detail, skips from
    intermediate ViT blocks, and deep supervision (the paper recipe).

    The output ``(B, num_classes, D, H, W)`` is written to
    ``output_key``. The encoder must fuse the modalities
    (``fusion_depth`` is not ``None``).

    Levels are fine to coarse, level ``l`` at ``H / 2^l``; with patch size 16
    there are five.
    """

    kind: Literal["unet_seg"] = "unet_seg"
    output_key: str = "mask_segmentation"
    num_classes: int
    # Widths and residual blocks of the convolutional encoder, per level.
    skip_channels: tuple[Annotated[int, Field(gt=0)], ...] = (32, 32, 64, 128, 192)
    skip_blocks: tuple[Annotated[int, Field(gt=0)], ...] = (2, 4, 4, 2, 1)
    # ViT blocks whose tokens also go to the decoder; None: L/4, L/2 and 3L/4.
    # The first enters at level 1, the next ones at coarser levels.
    vit_skip_layers: tuple[Annotated[int, Field(gt=0)], ...] | None = None
    vit_skip_channels: tuple[Annotated[int, Field(gt=0)], ...] = (64, 128, 256)
    bottleneck_channels: int = Field(default=256, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    def output_keys(self) -> tuple[str, ...]:
        return (self.output_key,)

    def build(self, feat_dim: int, ctx: TaskBuildContext) -> nn.Module:
        k, L = ctx.fusion_depth, ctx.num_blocks
        if k is None:
            raise ValueError(
                "The segmentation head needs fused tokens; set Encoder.fusion_depth."
            )
        if 2 ** (len(self.skip_channels) - 1) != ctx.patch_size:
            raise ValueError(
                f"skip_channels needs one width per level from full resolution "
                f"to the patch grid (patch size {ctx.patch_size})."
            )
        layers = self.vit_skip_layers or (L // 4, L // 2, 3 * L // 4)
        if list(layers) != sorted(set(layers)) or not 0 < layers[0] <= layers[-1] < L:
            raise ValueError(
                f"vit_skip_layers must be ascending blocks in [1, {L - 1}]; got {layers}."
            )
        return SegHeadModule(
            feat_dim=feat_dim,
            num_classes=self.num_classes,
            output_key=self.output_keys()[0],
            n_prefix=ctx.n_prefix,
            in_channels=ctx.num_input_channels,
            tap_layers=tuple(layers),
            # before the fusion, a block has one token stream per modality
            pre_fusion=[layer < k for layer in layers],
            skip_channels=self.skip_channels,
            skip_blocks=self.skip_blocks,
            vit_skip_channels=self.vit_skip_channels,
            bottleneck_channels=self.bottleneck_channels,
            dropout=self.dropout,
        )


HeadConfig = Annotated[ClsHead | UNetSegHead, Field(discriminator="kind")]


# --------------------------------------------------------------------- model


class McDINOConfig(ConfigBase):
    """A complete model: ``McDINO(config)``."""

    encoder: Encoder
    # Heads by task name. The name is the key of the task's target in training.
    tasks: dict[str, HeadConfig]
    # Channel names in input order; their number is the channel count C.
    channels: list[str]

    @model_validator(mode="after")
    def _check_output_keys_are_unique(self) -> Self:
        seen: dict[str, str] = {}
        for name, head in self.tasks.items():
            for key in head.output_keys():
                if key in seen:
                    raise ValueError(
                        f"output key {key!r} is written by both task {seen[key]!r} "
                        f"and task {name!r}."
                    )
                seen[key] = name
        return self

    @model_validator(mode="after")
    def _check_the_encoder_for_the_channels(self) -> Self:
        C, encoder = len(self.channels), self.encoder
        if encoder.fusion_depth == 0 and C != 3:
            if not encoder.finetune.train_patch_embed:
                raise ValueError(
                    f"fusion_depth=0 (early fusion) with C={C} replaces the "
                    "pretrained patch embedding with a randomly initialized one, "
                    "which must be trained; set finetune.train_patch_embed=True."
                )
        if encoder.continuous_fusion and C < 2:
            raise ValueError(f"Continuous fusion requires C > 1; got C={C}.")
        return self


# ------------------------------------------------------------------ training


class TrainConfig(ConfigBase):
    """Settings of the training loop.

    The paper states the optimizer and its learning rate only. The other
    defaults are those of the 2D runs behind the paper.
    """

    epochs: int = Field(default=10, gt=0)
    # Per optimizer step with gradient accumulation; the paper uses 8, and 32
    # for microscopy.
    batch_size: int = Field(default=8, gt=0)
    # Linear warm-up, then cosine decay to ``min_lr_ratio`` of the peak. The
    # paper uses 500 steps for radiology and 200 for 2D classification.
    warmup_steps: int = Field(default=500, ge=0)
    min_lr_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    grad_clip: float | None = Field(default=1.0, gt=0.0)
    # Decay per optimizer step of the EMA of the trained weights; None: no
    # EMA. In the first steps the decay is lower, min(ema_decay, (1 + n) /
    # (10 + n)) at step n, so that the EMA of a short run is not dominated by
    # the initial weights.
    ema_decay: float | None = Field(default=0.999, gt=0.0, lt=1.0)
    # Z-score every image channel over its own voxels before the model.
    zscore: bool = True
    num_workers: int = Field(default=4, ge=0)
    seed: int = 0
    precision: str = "bf16-mixed"
    # The logged value that selects ``best.ckpt``, e.g. "val_ema/cls/auroc"
    # with mode "max". None: the validation loss, of the EMA weights if there
    # is an EMA. Used only with a validation set.
    monitor: str | None = None
    monitor_mode: Literal["min", "max"] = "min"
    out_dir: str = "runs/mcdino"

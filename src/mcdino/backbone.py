"""The DINOv3 backbones of the paper and their finetune strategy.

ViT-S/16, ViT-B/16 and ViT-L/16, pretrained on LVD-1689M. The weights come
from the gated Hugging Face repositories; this package does not redistribute
them. To add a backbone, add it to the three tables below.
"""

from typing import TYPE_CHECKING, Any, Literal, cast

import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, PreTrainedModel

if TYPE_CHECKING:
    from mcdino.config import Finetune

DinoBackbone = Literal["dino_small", "dino_base", "dino_large"]

DINO_HF_IDS: dict[str, str] = {
    "dino_small": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dino_base": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dino_large": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}

# Number of transformer blocks L.
DINO_NUM_BLOCKS: dict[str, int] = {
    "dino_small": 12,
    "dino_base": 12,
    "dino_large": 24,
}


def build_dino_backbone(name: DinoBackbone, in_channels: int = 3) -> PreTrainedModel:
    """Load a DINOv3 backbone from Hugging Face (or its local cache).

    ``in_channels`` other than 3 replaces the pretrained patch embedding with
    a randomly initialized one (early fusion with C != 3).
    """
    if name not in DINO_HF_IDS:
        raise ValueError(
            f"Unknown DINO backbone {name!r}; must be one of {list(DINO_HF_IDS)}."
        )
    backbone: PreTrainedModel = AutoModel.from_pretrained(
        DINO_HF_IDS[name], attn_implementation="sdpa"
    )
    if in_channels != 3:
        embeddings: Any = backbone.embeddings
        old = cast(nn.Conv2d, embeddings.patch_embeddings)
        embeddings.patch_embeddings = nn.Conv2d(
            in_channels,
            old.out_channels,
            kernel_size=cast(tuple[int, int], old.kernel_size),
            stride=cast(tuple[int, int], old.stride),
            padding=cast(tuple[int, int], old.padding),
            bias=old.bias is not None,
        )
    return backbone


def apply_finetune(strategy: "Finetune", backbone: PreTrainedModel) -> nn.Module:
    """Freeze the backbone and, for LoRA, add the adapters.

    Returns the backbone, wrapped by PEFT for LoRA. One adapter set covers all
    blocks and is shared by all modalities.
    """
    model: nn.Module = backbone
    if strategy.kind == "lora":
        model = get_peft_model(
            backbone,
            LoraConfig(
                r=strategy.r,
                lora_alpha=strategy.lora_alpha,
                target_modules=strategy.target_modules,
                lora_dropout=strategy.lora_dropout,
                bias="none",
            ),
        )
    else:
        backbone.requires_grad_(False)
    if strategy.train_patch_embed:
        embeddings = cast(nn.Module, model.embeddings)
        for name, param in embeddings.named_parameters():
            if name.startswith("patch_embedding"):
                param.requires_grad = True
    return model

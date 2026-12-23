"""The trainable parameter counts of the paper recipe (Sec. 4.2).

"For ViT-L, the adapters (3.1M) and W add 6.3M to 17.8M trainable parameters
for C=3 to 14, which is 2-6% of the backbone."

The model is built on the real DINOv3 ViT-L/16 architecture with random
weights, so the test needs no download.
"""

from unittest.mock import patch

import pytest
import torch.nn as nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from mcdino import McDINO, default_config

D, BLOCKS, MLP, RANK = 1024, 24, 4096, 8


def _vit_large(name, in_channels: int = 3):
    assert name == "dino_large" and in_channels == 3
    return DINOv3ViTModel(
        DINOv3ViTConfig(
            hidden_size=D,
            num_hidden_layers=BLOCKS,
            num_attention_heads=16,
            intermediate_size=MLP,
            patch_size=16,
            num_register_tokens=4,
        )
    )


def _count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


@pytest.mark.parametrize(
    "channels,total_millions", [(3, 6.3), (14, 17.8)], ids=["C=3", "C=14"]
)
def test_trainable_parameters_match_the_paper(channels, total_millions):
    cfg = default_config(channels=channels, spatial_dims=2, task="cls", num_classes=2)
    with patch("mcdino.backbone.build_dino_backbone", _vit_large):
        model = McDINO(cfg)

    names = dict(model.named_parameters())
    lora = sum(p.numel() for n, p in names.items() if "lora_" in n)
    fusion = _count(model.encoder.fusion)
    head = _count(model.tasks)
    backbone = sum(p.numel() for n, p in names.items() if not p.requires_grad)

    # Rank-8 adapters on q, k, v (D -> D) and on the two MLP projections
    # (D <-> 4D) of every block.
    per_block = 3 * RANK * (D + D) + 2 * RANK * (D + MLP)
    assert lora == BLOCKS * per_block == 3_145_728
    assert round(lora / 1e6, 1) == 3.1
    # W in R^{D x CD}.
    assert fusion == channels * D * D
    # Nothing else trains but the task head.
    assert _count(model) == lora + fusion + head
    assert round((lora + fusion) / 1e6, 1) == total_millions
    assert 0.02 <= (lora + fusion) / backbone <= 0.06

"""The encoder on the real DINOv3 architecture of ``transformers``.

The other tests use ``FakeDinoBackbone``, which cannot show a change of the
``transformers`` API. This model is small and has random weights, so the test
needs no download.
"""

from unittest.mock import patch

import pytest
import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from mcdino import McDINO, default_config

BLOCKS = 12  # as "dino_small", so that k = L/2 of the recipe is valid


def _tiny_vit(name, in_channels: int = 3):
    assert in_channels == 3
    return DINOv3ViTModel(
        DINOv3ViTConfig(
            hidden_size=32,
            num_hidden_layers=BLOCKS,
            num_attention_heads=2,
            intermediate_size=64,
            patch_size=16,
            num_register_tokens=4,
        )
    )


@pytest.mark.parametrize(
    "task,key,shape",
    [("cls", "logits", (2, 5)), ("seg", "mask_segmentation", (2, 5, 32, 32))],
)
def test_forward_on_the_real_architecture(task, key, shape):
    cfg = default_config(
        channels=4, spatial_dims=2, task=task, num_classes=5, backbone="dino_small"
    )
    with patch("mcdino.backbone.build_dino_backbone", _tiny_vit):
        model = McDINO(cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 4, 32, 32))
    assert out[key].shape == shape

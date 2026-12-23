from dataclasses import dataclass
from unittest.mock import patch

import pytest
import threadpoolctl
import torch
import torch.nn as nn

# Cap the CPU thread pools: on many-core hosts the default pool (one thread per
# visible core) makes the small CPU forward passes in these tests ~20x slower.
# Only ever lower the count, so small runners keep torch's own default.
_N_THREADS = min(8, torch.get_num_threads())
torch.set_num_threads(_N_THREADS)
threadpoolctl.threadpool_limits(_N_THREADS)


@dataclass
class FakeDinoConfig:
    """Mimics DINOv3ViTConfig with the attributes accessed by the codebase."""

    hidden_size: int = 384
    patch_size: int = 16
    num_register_tokens: int = 4
    num_hidden_layers: int = 12
    num_attention_heads: int = 6
    image_size: int = 224
    num_channels: int = 3
    layer_norm_eps: float = 1e-5
    rope_theta: float = 100.0


class FakeEmbeddings(nn.Module):
    """Mimics DINOv3ViTEmbeddings: patch_embeddings + cls/register tokens."""

    def __init__(self, config: FakeDinoConfig):
        super().__init__()
        self.config = config
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.register_tokens = nn.Parameter(
            torch.zeros(1, config.num_register_tokens, config.hidden_size)
        )
        self.patch_embeddings = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        B = pixel_values.shape[0]
        patches = self.patch_embeddings(pixel_values)  # (B, D, H', W')
        patches = patches.flatten(2).transpose(1, 2)  # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)
        reg = self.register_tokens.expand(B, -1, -1)
        return torch.cat([cls, reg, patches], dim=1)


class FakeRopeEmbeddings(nn.Module):
    """Mimics DINOv3ViTRotaryEmbedding: returns (cos, sin) tuple."""

    def __init__(self, config: FakeDinoConfig):
        super().__init__()
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.patch_size = config.patch_size

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, H, W = pixel_values.shape
        n_patches = (H // self.patch_size) * (W // self.patch_size)
        zeros = torch.zeros(n_patches, self.head_dim, device=pixel_values.device)
        return zeros, zeros


class FakeLayer(nn.Module):
    """Mimics DINOv3ViTLayer: single-head SDPA with residual."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.ModuleDict(
            {
                "q_proj": nn.Linear(hidden_size, hidden_size),
                "k_proj": nn.Linear(hidden_size, hidden_size),
                "v_proj": nn.Linear(hidden_size, hidden_size),
            }
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_embeddings=None,
    ) -> torch.Tensor:
        q = self.attention["q_proj"](hidden_states).unsqueeze(1)  # (N, 1, T, F)
        k = self.attention["k_proj"](hidden_states).unsqueeze(1)
        v = self.attention["v_proj"](hidden_states).unsqueeze(1)
        attn = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask
        )
        return hidden_states + attn.squeeze(1)


class FakeDinoEncoder(nn.Module):
    """Mimics DINOv3ViTEncoder: holds the transformer blocks as ``layer``."""

    def __init__(self, config: FakeDinoConfig):
        super().__init__()
        self.layer = nn.ModuleList(
            [FakeLayer(config.hidden_size) for _ in range(config.num_hidden_layers)]
        )


class FakeDinoBackbone(nn.Module):
    """Lightweight stand-in for DINOv3ViTModel used in tests.

    Matches the real model's structure:
      - config
      - embeddings (DINOv3ViTEmbeddings)
      - rotary_emb (DINOv3ViTRotaryEmbedding)
      - model (DINOv3ViTEncoder, holding ``layer``)
      - norm (LayerNorm)

    The blocks are at ``model.layer``, as in the real model.
    """

    def __init__(self, hidden_size: int = 384, patch_size: int = 16):
        super().__init__()
        config = FakeDinoConfig(hidden_size=hidden_size, patch_size=patch_size)
        self.config = config
        self.embeddings = FakeEmbeddings(config)
        self.rotary_emb = FakeRopeEmbeddings(config)
        self.model = FakeDinoEncoder(config)
        self.norm = nn.LayerNorm(hidden_size, eps=config.layer_norm_eps)


DINO_CONFIGS = {
    "dino_small": (384, 16),
    "dino_base": (768, 16),
    "dino_large": (1024, 16),
}


def _fake_build_dino_backbone(name, in_channels: int = 3):
    """Fake for ``mcdino.backbone.build_dino_backbone``.

    Returns a ``FakeDinoBackbone`` and applies the same in_channels rewire the
    real function does, so McDINO tests can exercise the fusion_depth=0 in_channels=M
    path without hitting HuggingFace.
    """
    if name not in DINO_CONFIGS:
        raise ValueError(f"Unknown DINO backbone {name!r}")
    hidden_size, patch_size = DINO_CONFIGS[name]
    backbone = FakeDinoBackbone(hidden_size=hidden_size, patch_size=patch_size)
    if in_channels != 3:
        old_conv = backbone.embeddings.patch_embeddings
        backbone.embeddings.patch_embeddings = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
    return backbone


@pytest.fixture(autouse=True, scope="session")
def mock_dino_download():
    """Patch DINO backbone loading to avoid HuggingFace downloads in all tests."""
    with patch(
        "mcdino.backbone.build_dino_backbone",
        _fake_build_dino_backbone,
    ):
        yield

"""Tests for the channel alignment A(l) of Sec. 5.4 (``experiments/``)."""

from unittest.mock import patch

import pytest
import torch
from channel_alignment.alignment import channel_alignment, linear_cka
from transformers import DINOv3ViTConfig, DINOv3ViTModel

L = 12


@pytest.fixture(autouse=True)
def tiny_dinov3():
    """The real DINOv3 architecture, small and with random weights."""
    torch.manual_seed(0)
    config = DINOv3ViTConfig(
        hidden_size=64,
        num_hidden_layers=L,
        num_attention_heads=4,
        intermediate_size=128,
        patch_size=16,
        num_register_tokens=4,
    )
    model = DINOv3ViTModel(config)
    with patch("mcdino.backbone.build_dino_backbone", lambda name: model):
        yield


class TestLinearCKA:
    def test_identical_representations_give_one(self):
        x = torch.randn(200, 16)
        assert linear_cka(x, x).item() == pytest.approx(1.0)

    def test_invariant_to_rotation_scale_and_shift(self):
        torch.manual_seed(0)
        x = torch.randn(200, 16)
        q, _ = torch.linalg.qr(torch.randn(16, 16))
        y = 3.5 * x @ q + torch.randn(16)
        assert linear_cka(x, y).item() == pytest.approx(1.0, abs=1e-6)

    def test_independent_representations_give_a_low_value(self):
        torch.manual_seed(0)
        value = linear_cka(torch.randn(4000, 8), torch.randn(4000, 8)).item()
        assert 0.0 <= value < 0.05

    def test_symmetric_and_bounded(self):
        torch.manual_seed(0)
        x, y = torch.randn(300, 12), torch.randn(300, 20)
        y[:, :6] += x[:, :6]
        a, b = linear_cka(x, y).item(), linear_cka(y, x).item()
        assert a == pytest.approx(b)
        assert 0.0 < a < 1.0

    def test_different_feature_widths_are_allowed_but_not_sample_counts(self):
        linear_cka(torch.randn(50, 4), torch.randn(50, 9))
        with pytest.raises(ValueError, match="expected"):
            linear_cka(torch.randn(50, 4), torch.randn(40, 4))


class TestChannelAlignment:
    def test_one_value_per_fusion_depth(self):
        torch.manual_seed(0)
        curve = channel_alignment(torch.randn(4, 3, 32, 32), backbone="dino_small")
        assert curve.shape == (L + 1,)
        assert torch.isfinite(curve).all()
        assert ((curve >= 0) & (curve <= 1 + 1e-6)).all()

    def test_identical_channels_are_fully_aligned_at_every_depth(self):
        torch.manual_seed(0)
        one = torch.randn(4, 1, 32, 32)
        curve = channel_alignment(one.expand(-1, 3, -1, -1), backbone="dino_small")
        assert torch.allclose(curve, torch.ones(L + 1), atol=1e-5)

    def test_unrelated_channels_are_less_aligned_than_identical_ones(self):
        torch.manual_seed(0)
        curve = channel_alignment(torch.randn(8, 3, 32, 32), backbone="dino_small")
        assert curve[0] < 0.9

    def test_channel_order_does_not_matter(self):
        torch.manual_seed(0)
        x = torch.randn(4, 3, 32, 32)
        torch.manual_seed(1)
        a = channel_alignment(x, backbone="dino_small")
        torch.manual_seed(1)
        b = channel_alignment(x[:, [2, 0, 1]], backbone="dino_small")
        assert torch.allclose(a, b, atol=1e-6)

    def test_a_volume_counts_as_its_slices(self):
        torch.manual_seed(0)
        vol = torch.randn(2, 3, 2, 32, 32)
        slices = vol.permute(0, 2, 1, 3, 4).reshape(4, 3, 32, 32)
        torch.manual_seed(1)
        a = channel_alignment(vol, backbone="dino_small")
        torch.manual_seed(1)
        b = channel_alignment(slices, backbone="dino_small")
        assert torch.equal(a, b)

    def test_bad_inputs_are_rejected(self):
        with pytest.raises(ValueError, match="two or more channels"):
            channel_alignment(torch.randn(2, 1, 32, 32), backbone="dino_small")
        with pytest.raises(ValueError, match="images must be"):
            channel_alignment(torch.randn(3, 32, 32), backbone="dino_small")

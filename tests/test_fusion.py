"""Tests for the fusion layer that merges the M streams at depth k."""

import pytest
import torch

from mcdino.config import ConcatLinear
from mcdino.fusion import ConcatLinearFusion

N, M, T, F = 2, 3, 7, 16


def test_config_builds_the_module():
    op = ConcatLinear().build(F, M)
    assert isinstance(op, ConcatLinearFusion)


def test_forward_shape():
    op = ConcatLinearFusion(feature_dim=F, n_modalities=M)
    assert op(torch.randn(N, M, T, F)).shape == (N, T, F)


def test_modality_count_mismatch_raises():
    op = ConcatLinearFusion(feature_dim=F, n_modalities=M)
    with pytest.raises(ValueError, match=f"Expected M={M}"):
        op(torch.randn(N, M + 1, T, F))


@pytest.mark.parametrize("n_modalities", [2, 3, 8, 14])
def test_initial_output_is_the_modality_mean(n_modalities):
    """Paper: W_0 = 1/C [I, ..., I], so the layer starts as the channel mean."""
    torch.manual_seed(0)
    op = ConcatLinearFusion(feature_dim=F, n_modalities=n_modalities)
    x = torch.randn(N, n_modalities, T, F)
    with torch.no_grad():
        out = op(x)
    assert torch.allclose(out, x.mean(dim=1), atol=1e-6)


def test_initial_weight_is_scaled_identity_blocks():
    op = ConcatLinearFusion(feature_dim=F, n_modalities=M)
    expected = torch.cat([torch.eye(F) / M] * M, dim=1)
    assert torch.equal(op.proj.weight, expected)
    assert op.proj.bias is None  # W in R^{D x CD}, as in the paper


def test_weight_is_trainable():
    op = ConcatLinearFusion(feature_dim=F, n_modalities=M)
    op(torch.randn(N, M, T, F)).sum().backward()
    assert op.proj.weight.requires_grad
    assert op.proj.weight.grad is not None

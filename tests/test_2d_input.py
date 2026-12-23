"""A 2D image ``(B, C, H, W)`` runs as a volume of depth 1."""

import pytest
import torch

from mcdino import McDINO, McDINOConfig
from mcdino.config import ClsHead, Encoder, HeadConfig, UNetSegHead

B, C, H, W = 2, 4, 32, 32
N_CLASSES = 3


def _model(task: HeadConfig) -> McDINO:
    cfg = McDINOConfig(
        channels=[f"ch{i}" for i in range(C)],
        encoder=Encoder(backbone="dino_small", fusion_depth=6),
        tasks={"task": task},
    )
    return McDINO(cfg).eval()


CLS = ClsHead(num_classes=N_CLASSES, depth_pooling="mean")
SEG_HEADS = {"unet": UNetSegHead(num_classes=N_CLASSES)}


def test_classification_on_a_2d_image():
    torch.manual_seed(0)
    model = _model(CLS)
    x = torch.randn(B, C, H, W)
    with torch.no_grad():
        out_2d = model(x)["logits"]
        out_3d = model(x.unsqueeze(2))["logits"]
    assert out_2d.shape == (B, N_CLASSES)
    assert torch.equal(out_2d, out_3d)


def test_attention_pooling_over_one_slice_is_the_identity():
    """The 3D classification chain gives the same logits on a 2D image as the
    2D chain, when the heads share weights: pooling one slice changes nothing."""
    torch.manual_seed(0)
    mean_model = _model(CLS)
    mil_model = _model(ClsHead(num_classes=N_CLASSES))
    mil_model.load_state_dict(mean_model.state_dict(), strict=False)
    x = torch.randn(B, C, H, W)
    with torch.no_grad():
        assert torch.allclose(
            mean_model(x)["logits"], mil_model(x)["logits"], atol=1e-6
        )


@pytest.mark.parametrize("head", list(SEG_HEADS))
def test_segmentation_on_a_2d_image_has_no_depth_axis(head):
    torch.manual_seed(0)
    model = _model(SEG_HEADS[head])
    x = torch.randn(B, C, H, W)
    with torch.no_grad():
        out_2d = model(x)["mask_segmentation"]
        out_3d = model(x.unsqueeze(2))["mask_segmentation"]
    assert out_2d.shape == (B, N_CLASSES, H, W)
    assert out_3d.shape == (B, N_CLASSES, 1, H, W)
    assert torch.equal(out_2d, out_3d.squeeze(2))


def test_a_volume_keeps_its_depth_axis():
    model = _model(SEG_HEADS["unet"])
    with torch.no_grad():
        out = model(torch.randn(B, C, 3, H, W))["mask_segmentation"]
    assert out.shape == (B, N_CLASSES, 3, H, W)


@pytest.mark.parametrize("shape", [(C, H, W), (B, C, 1, 1, H, W)])
def test_other_ranks_are_rejected(shape):
    model = _model(CLS)
    with pytest.raises(ValueError, match="McDINO expects"):
        model(torch.randn(*shape))

"""End-to-end head forward tests.

Uses the ``FakeDinoBackbone`` monkey-patched by ``conftest.py``. Each test
constructs a ``McDINO`` for one head configuration, runs one forward
pass, and asserts the output-dict shape for every configured key.
"""

from typing import Literal

import torch

from mcdino import McDINO
from mcdino.config import (
    ClsHead,
    Encoder,
    HeadConfig,
    McDINOConfig,
    UNetSegHead,
)

BACKBONE = "dino_small"
IMAGE_SIZE = (224, 224)
MODALITIES = ["t2", "dwi", "adc"]

SegTask = Literal["lesion", "organ", "grade"]
SEG_N_CLASSES: dict[SegTask, int] = {"lesion": 3, "organ": 11, "grade": 5}


def _tasks_dict(
    num_classes: int,
    *,
    pool_depth: bool,
    seg_tasks: tuple[SegTask, ...] = (),
) -> dict[str, HeadConfig]:
    tasks: dict[str, HeadConfig] = {
        "cls": ClsHead(
            num_classes=num_classes,
            depth_pooling="attention" if pool_depth else "mean",
        ),
    }
    for task in seg_tasks:
        tasks[f"seg_{task}"] = UNetSegHead(
            output_key=f"{task}_segmentation", num_classes=SEG_N_CLASSES[task]
        )
    return tasks


def _run(cfg: McDINOConfig, *, B: int = 2, D: int = 4) -> dict[str, torch.Tensor]:
    model = McDINO(cfg)
    x = torch.randn(B, len(MODALITIES), D, *IMAGE_SIZE)
    with torch.no_grad():
        return model(x)


class TestClsOnly:
    def test_slice_cls_k0(self):
        cfg = McDINOConfig(
            channels=["t2", "dwi", "adc"],
            encoder=Encoder(backbone=BACKBONE, fusion_depth=0),
            tasks=_tasks_dict(2, pool_depth=False),
        )
        out = _run(cfg, D=1)
        assert out["logits"].shape == (2, 2)
        assert "lesion_segmentation" not in out

    def test_volume_cls_k0(self):
        cfg = McDINOConfig(
            channels=["t2", "dwi", "adc"],
            encoder=Encoder(backbone=BACKBONE, fusion_depth=0),
            tasks=_tasks_dict(2, pool_depth=True),
        )
        out = _run(cfg)
        assert out["logits"].shape == (2, 2)


class TestClsPlusSeg:
    def test_volume_cls_with_lesion_seg(self):
        cfg = McDINOConfig(
            channels=["t2", "dwi", "adc"],
            encoder=Encoder(backbone=BACKBONE, fusion_depth=0),
            tasks=_tasks_dict(2, pool_depth=True, seg_tasks=("lesion",)),
        )
        out = _run(cfg)
        assert out["logits"].shape == (2, 2)
        assert out["lesion_segmentation"].shape == (2, 3, 4, 224, 224)
        assert "organ_segmentation" not in out
        assert "grade_segmentation" not in out

    def test_volume_cls_with_all_seg(self):
        cfg = McDINOConfig(
            channels=["t2", "dwi", "adc"],
            encoder=Encoder(backbone=BACKBONE, fusion_depth=0),
            tasks=_tasks_dict(
                2, pool_depth=True, seg_tasks=("lesion", "organ", "grade")
            ),
        )
        out = _run(cfg)
        assert out["logits"].shape == (2, 2)
        assert out["lesion_segmentation"].shape == (2, 3, 4, 224, 224)
        assert out["organ_segmentation"].shape == (2, 11, 4, 224, 224)
        assert out["grade_segmentation"].shape == (2, 5, 4, 224, 224)

    def test_slice_cls_with_lesion_seg(self):
        cfg = McDINOConfig(
            channels=["t2", "dwi", "adc"],
            encoder=Encoder(backbone=BACKBONE, fusion_depth=0),
            tasks=_tasks_dict(2, pool_depth=False, seg_tasks=("lesion",)),
        )
        out = _run(cfg, D=1)
        assert out["logits"].shape == (2, 2)
        assert out["lesion_segmentation"].shape == (2, 3, 1, 224, 224)

    def test_slice_cls_with_all_seg(self):
        cfg = McDINOConfig(
            channels=["t2", "dwi", "adc"],
            encoder=Encoder(backbone=BACKBONE, fusion_depth=0),
            tasks=_tasks_dict(
                2, pool_depth=False, seg_tasks=("lesion", "organ", "grade")
            ),
        )
        out = _run(cfg, D=1)
        assert out["logits"].shape == (2, 2)
        assert out["lesion_segmentation"].shape == (2, 3, 1, 224, 224)
        assert out["organ_segmentation"].shape == (2, 11, 1, 224, 224)
        assert out["grade_segmentation"].shape == (2, 5, 1, 224, 224)


class TestLateFusion:
    """fusion_depth=None: the modality axis carries M > 1; ``ModalityAgg`` takes the mean."""

    def test_late_slice_cls(self):
        cfg = McDINOConfig(
            channels=["t2", "dwi", "adc"],
            encoder=Encoder(backbone=BACKBONE, fusion_depth=None),
            tasks=_tasks_dict(2, pool_depth=False),
        )
        out = _run(cfg, D=1)
        assert out["logits"].shape == (2, 2)

    def test_late_volume_cls(self):
        cfg = McDINOConfig(
            channels=["t2", "dwi", "adc"],
            encoder=Encoder(backbone=BACKBONE, fusion_depth=None),
            tasks=_tasks_dict(2, pool_depth=True),
        )
        out = _run(cfg)
        assert out["logits"].shape == (2, 2)

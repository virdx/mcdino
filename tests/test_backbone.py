"""Tests for ``mcdino.backbone``.

Uses ``dino_small``. HuggingFace hub access is patched by
``conftest.py::mock_dino_download``.
"""

import pytest

from mcdino import backbone as backbone_module
from mcdino.backbone import apply_finetune
from mcdino.config import Frozen, LoRA


def build_dino_backbone(*args, **kwargs):
    """Indirect call so the conftest patch on ``backbone.build_dino_backbone``
    intercepts."""
    return backbone_module.build_dino_backbone(*args, **kwargs)


class TestBuildDinoBackbone:
    """Loading + optional patch-embed rewire."""

    def test_default_in_channels_3(self):
        backbone = build_dino_backbone("dino_small")
        assert backbone.config.hidden_size == 384
        assert backbone.config.patch_size == 16
        assert backbone.embeddings.patch_embeddings.in_channels == 3

    @pytest.mark.parametrize("in_channels", [1, 4, 5])
    def test_rewire_patch_embed(self, in_channels):
        backbone = build_dino_backbone("dino_small", in_channels=in_channels)
        conv = backbone.embeddings.patch_embeddings
        assert conv.in_channels == in_channels
        assert conv.out_channels == 384
        assert conv.kernel_size == (16, 16)

    def test_unknown_backbone_raises(self):
        with pytest.raises(ValueError, match="Unknown DINO backbone"):
            build_dino_backbone("dino_xxl")  # type: ignore[arg-type]


class TestApplyFinetuneFrozen:
    def test_freezes_all_params(self):
        backbone = build_dino_backbone("dino_small")
        finetuned = apply_finetune(Frozen(), backbone)
        assert all(not p.requires_grad for p in finetuned.parameters())

    def test_train_patch_embed_only(self):
        backbone = build_dino_backbone("dino_small")
        finetuned = apply_finetune(Frozen(train_patch_embed=True), backbone)
        # Patch embedding is trainable; prefix tokens are not.
        patch_trainable = [
            p.requires_grad
            for n, p in finetuned.embeddings.named_parameters()
            if n.startswith("patch_embedding")
        ]
        assert patch_trainable and all(patch_trainable)
        # cls token should stay frozen.
        cls_param = finetuned.embeddings.cls_token
        assert not cls_param.requires_grad


class TestApplyFinetuneLoRA:
    def test_registers_single_shared_adapter(self):
        backbone = build_dino_backbone("dino_small")
        finetuned = apply_finetune(
            LoRA(
                r=4,
                lora_alpha=8,
                target_modules=["k_proj", "q_proj", "v_proj"],
                lora_dropout=0.0,
            ),
            backbone,
        )
        assert hasattr(finetuned, "base_model")
        adapter_names = list(finetuned.peft_config.keys())
        assert len(adapter_names) == 1

    def test_trainable_params_are_only_lora(self):
        backbone = build_dino_backbone("dino_small")
        finetuned = apply_finetune(
            LoRA(
                r=4,
                lora_alpha=8,
                target_modules=["k_proj", "q_proj", "v_proj"],
                lora_dropout=0.0,
            ),
            backbone,
        )
        for name, param in finetuned.named_parameters():
            if param.requires_grad:
                assert "lora" in name.lower(), (
                    f"Expected only LoRA params to be trainable; got {name}"
                )

"""Tests for ``McDINOEncoder``.

Uses the ``FakeDinoBackbone`` monkey-patched by ``conftest.py``. All tests
the shapes of the outputs.

Test fixture defaults: ``dino_small`` (F=384, L=12), image 224x224 (H_p=W_p=14,
n_patches=196), M=3.
"""

import pytest
import torch

from mcdino import McDINO
from mcdino.config import ClsHead, Encoder, Frozen, LoRA, McDINOConfig
from mcdino.encoder import McDINOEncoder

MODALITIES = ["t2", "dwi", "adc"]
N_PATCHES = 14 * 14  # (224 / 16) ** 2 for dino_small
BASE_PREFIX_LEN = 5  # 1 CLS + 4 register tokens for dino_small


class TestK0Frozen:
    """k = 0, finetune = Frozen — the simplest end-to-end path."""

    @pytest.fixture
    def encoder(self):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=0,
            finetune=Frozen(),
            continuous_fusion=False,
        )
        return McDINOEncoder(cfg, MODALITIES)

    def test_public_attributes(self, encoder):
        # dino_small: F=384, patch=16, L=12, register_tokens=4 → base_prefix=5.
        assert encoder.feat_dim == 384
        assert encoder.patch_size == 16
        assert encoder.num_transformer_layers == 12
        assert encoder.base_prefix_len == 5
        assert encoder.n_modalities == 3

    def test_forward_shape(self, encoder):
        B, D, M, H, W = 2, 4, 3, 224, 224
        x = torch.randn(B, M, D, H, W)  # dataloader shape (B, C=M, D, H, W)
        features = encoder(x)
        # Canonical output: (B, D, M_out, T, F) with M_out=1 at fusion_depth=0.
        T = BASE_PREFIX_LEN + N_PATCHES
        assert features.shape == (B, D, 1, T, encoder.feat_dim)

    def test_forward_batch_of_one(self, encoder):
        # The reshape must not rely on B > 1.
        x = torch.randn(1, 3, 2, 224, 224)
        features = encoder(x)
        T = BASE_PREFIX_LEN + N_PATCHES
        assert features.shape == (1, 2, 1, T, encoder.feat_dim)


class TestK0OtherChannelCounts:
    """Early fusion for C != 3: a randomly initialized, trained patch-embed."""

    @pytest.mark.parametrize("n_channels", [2, 8, 14])
    @pytest.mark.parametrize("finetune", ["frozen", "lora"])
    def test_forward_and_trainable_patch_embed(self, n_channels, finetune):
        strategy = (
            Frozen(train_patch_embed=True)
            if finetune == "frozen"
            else _lora_cfg().model_copy(update={"train_patch_embed": True})
        )
        cfg = Encoder(backbone="dino_small", fusion_depth=0, finetune=strategy)
        encoder = McDINOEncoder(cfg, [f"ch{i}" for i in range(n_channels)])
        conv = encoder._dino.embeddings.patch_embeddings
        assert conv.in_channels == n_channels
        assert conv.weight.requires_grad
        # Prefix tokens stay frozen: only the new conv trains.
        assert not encoder._dino.embeddings.cls_token.requires_grad
        features = encoder(torch.randn(2, n_channels, 1, 32, 32))
        assert features.shape == (2, 1, 1, BASE_PREFIX_LEN + 4, encoder.feat_dim)

    def test_three_channels_keep_the_frozen_pretrained_patch_embed(self):
        cfg = Encoder(backbone="dino_small", fusion_depth=0, finetune=Frozen())
        encoder = McDINOEncoder(cfg, MODALITIES)
        conv = encoder._dino.embeddings.patch_embeddings
        assert conv.in_channels == 3
        assert not conv.weight.requires_grad


class TestK0ChannelCountMismatch:
    def test_wrong_channel_count_raises(self):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=0,
            finetune=Frozen(),
            continuous_fusion=False,
        )
        encoder = McDINOEncoder(cfg, MODALITIES)  # M=3
        x = torch.randn(1, 2, 1, 224, 224)  # C=2 != M=3
        with pytest.raises(ValueError, match="expected 3 channels"):
            encoder(x)

    def test_non_divisible_input_raises(self):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=0,
            finetune=Frozen(),
            continuous_fusion=False,
        )
        encoder = McDINOEncoder(cfg, MODALITIES)
        # dino_small patch_size=16; 250 not divisible by 16
        x = torch.randn(1, 3, 1, 250, 250)
        with pytest.raises(ValueError, match="multiples of the patch size"):
            encoder(x)

    def test_variable_input_size(self):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=0,
            finetune=Frozen(),
            continuous_fusion=False,
        )
        encoder = McDINOEncoder(cfg, MODALITIES)
        # Same encoder handles multiple divisible sizes.
        for H, W in [(224, 224), (256, 256), (160, 240)]:
            features = encoder(torch.randn(1, 3, 2, H, W))
            expected_n = (H // 16) * (W // 16)
            assert features.shape == (1, 2, 1, BASE_PREFIX_LEN + expected_n, 384)


class TestKNone:
    """k = None: per-modality all the way, no fusion inside encoder."""

    @pytest.fixture
    def encoder(self):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=None,
            finetune=Frozen(),
            continuous_fusion=False,
        )
        return McDINOEncoder(cfg, MODALITIES)

    def test_forward_shape_preserves_M(self, encoder):
        B, D, M = 2, 4, 3
        x = torch.randn(B, M, D, 224, 224)
        features = encoder(x)
        # (B, D, M_out=M, T, F)
        T = BASE_PREFIX_LEN + N_PATCHES
        assert features.shape == (B, D, M, T, encoder.feat_dim)

    def test_no_fusion_module(self, encoder):
        assert encoder.fusion is None


class TestKMid:
    """0 < k < L: per-modality preamble + fusion + shared trunk."""

    @pytest.mark.parametrize("k", [1, 6, 11])
    def test_forward_shape(self, k):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=k,
            finetune=Frozen(),
            continuous_fusion=False,
        )
        encoder = McDINOEncoder(cfg, MODALITIES)
        assert encoder.fusion is not None
        B, D, M = 2, 4, 3
        x = torch.randn(B, M, D, 224, 224)
        features = encoder(x)
        # (B, D, M_out=1, T, F) — M was collapsed by fusion at layer k.
        T = BASE_PREFIX_LEN + N_PATCHES
        assert features.shape == (B, D, 1, T, encoder.feat_dim)


class TestKEqualsL:
    """k = L: per-modality all L layers, fuse at exit, no shared trunk."""

    @pytest.fixture
    def encoder(self):
        cfg = Encoder(
            backbone="dino_small",  # L = 12
            fusion_depth=12,
            finetune=Frozen(),
            continuous_fusion=False,
        )
        return McDINOEncoder(cfg, MODALITIES)

    def test_forward_shape(self, encoder):
        B, D, M = 2, 4, 3
        x = torch.randn(B, M, D, 224, 224)
        features = encoder(x)
        T = BASE_PREFIX_LEN + N_PATCHES
        assert features.shape == (B, D, 1, T, encoder.feat_dim)

    def test_fusion_built(self, encoder):
        assert encoder.fusion is not None


class TestCrossTalk:
    """Continuous fusion: all blocks run on the joint sequence."""

    def test_forward_shape_k_none(self):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=None,
            finetune=Frozen(),
            continuous_fusion=True,
        )
        encoder = McDINOEncoder(cfg, MODALITIES)
        B, D, M = 2, 4, 3
        x = torch.randn(B, M, D, 224, 224)
        features = encoder(x)
        # Continuous fusion + fusion_depth=None returns the flat joint sequence
        # ``[prefix | mod0 patches | ... | mod(M-1) patches]`` with M_out=1
        # and T = base_prefix_len + M * n_patches. No learned M→1 collapse —
        # full-attention over the joint at every one of the L layers is the
        # fusion.
        T = BASE_PREFIX_LEN + M * N_PATCHES
        assert features.shape == (B, D, 1, T, encoder.feat_dim)

    def test_no_continuous_fusion_no_module_state(self):
        """Without continuous fusion there is no module and no modality embedding."""
        encoder = McDINOEncoder(
            Encoder(backbone="dino_small", fusion_depth=6, finetune=Frozen()),
            MODALITIES,
        )
        assert encoder.continuous_fusion is None
        assert not any("modality_embedding" in k for k in encoder.state_dict())

    def test_modality_embedding_parameter_shape(self):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=None,
            finetune=Frozen(),
            continuous_fusion=True,
        )
        encoder = McDINOEncoder(cfg, MODALITIES)
        assert encoder.continuous_fusion is not None
        emb = encoder.continuous_fusion.modality_embedding
        assert emb.shape == (3, 1, 384)  # (M, 1, F)
        assert emb.requires_grad  # trainable even when backbone is frozen


# LoRA


def _lora_cfg(r: int = 4) -> LoRA:
    return LoRA(
        r=r,
        lora_alpha=r * 2,
        target_modules=["k_proj", "q_proj", "v_proj"],
        lora_dropout=0.0,
    )


class TestLoRA:
    """LoRA path: one shared backbone with a single modality-agnostic adapter."""

    @pytest.mark.parametrize("k", [None, 6])
    def test_forward_shape(self, k):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=k,
            finetune=_lora_cfg(),
            continuous_fusion=False,
        )
        encoder = McDINOEncoder(cfg, MODALITIES)
        B, D, M = 2, 4, 3
        x = torch.randn(B, M, D, 224, 224)
        features = encoder(x)
        M_out = M if k is None else 1
        T = BASE_PREFIX_LEN + N_PATCHES
        assert features.shape == (B, D, M_out, T, encoder.feat_dim)

    @pytest.mark.parametrize("k", [None, 0, 6, 12])
    def test_single_shared_lora_adapter(self, k):
        """One modality-agnostic adapter, regardless of fusion regime."""
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=k,
            finetune=_lora_cfg(),
            continuous_fusion=False,
        )
        encoder = McDINOEncoder(cfg, MODALITIES)
        adapters = list(encoder._backbone.peft_config.keys())
        assert len(adapters) == 1


# Config validation


class TestValidateConfigRaises:
    """Every illegal config combination is a ``ValueError`` of the config,
    before a model is built."""

    def _base_cfg(self, **overrides):
        defaults = dict(
            backbone="dino_small",
            fusion_depth=None,
            finetune=Frozen(),
            continuous_fusion=False,
        )
        defaults.update(overrides)
        return Encoder(**defaults)

    def _model_cfg(self, channels, **overrides):
        return McDINOConfig(
            encoder=self._base_cfg(**overrides),
            tasks={"cls": ClsHead(num_classes=2)},
            channels=channels,
        )

    def test_k_out_of_range(self):
        with pytest.raises(ValueError, match="fusion_depth=100 out of range"):
            self._base_cfg(fusion_depth=100)  # dino_small has L=12

    def test_k_negative(self):
        with pytest.raises(ValueError, match="fusion_depth=-1 out of range"):
            self._base_cfg(fusion_depth=-1)

    @pytest.mark.parametrize("k", [0, 6, 12])
    def test_continuous_fusion_with_a_fusion_depth_raises(self, k):
        with pytest.raises(ValueError, match=r"set fusion_depth=None"):
            self._base_cfg(fusion_depth=k, continuous_fusion=True)

    def test_continuous_fusion_requires_C_gt_1(self):
        with pytest.raises(ValueError, match="Continuous fusion requires C > 1"):
            self._model_cfg(["t2"], continuous_fusion=True)

    def test_k0_with_C_ne_3_needs_a_trained_patch_embed(self):
        """fusion_depth=0 with C != 3 swaps in a random patch-embed; frozen, it is useless."""
        with pytest.raises(ValueError, match="train_patch_embed=True"):
            self._model_cfg(["t2", "dwi"], fusion_depth=0)
        with pytest.raises(ValueError, match="train_patch_embed=True"):
            self._model_cfg(["t2", "dwi", "adc", "b1400"], fusion_depth=0)
        self._model_cfg(MODALITIES, fusion_depth=0)  # C = 3: the pretrained one

    def test_model_copy_does_not_skip_the_checks(self):
        """``model_copy(update=...)`` does not validate; the model does."""
        cfg = self._model_cfg(["t2", "dwi"], fusion_depth=6)
        bad = cfg.model_copy(
            update={"encoder": cfg.encoder.model_copy(update={"fusion_depth": 0})}
        )
        with pytest.raises(ValueError, match="train_patch_embed=True"):
            McDINO(bad)

    def test_valid_configs_dont_raise(self):
        """A few known-good configs should construct cleanly."""
        McDINOEncoder(self._base_cfg(fusion_depth=0), MODALITIES)
        McDINOEncoder(self._base_cfg(fusion_depth=None), MODALITIES)
        McDINOEncoder(self._base_cfg(fusion_depth=6), MODALITIES)
        McDINOEncoder(
            self._base_cfg(fusion_depth=None, continuous_fusion=True), MODALITIES
        )


class TestTaps:
    """``encode`` also returns the tokens after chosen blocks."""

    def _encoder(self, k):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=k,
            finetune=Frozen(train_patch_embed=True),
        )
        return McDINOEncoder(cfg, ["a", "b", "c", "d"]).eval()

    @pytest.mark.parametrize(
        "k,streams", [(6, [4, 1, 1]), (0, [1, 1, 1]), (12, [4, 4, 4])]
    )
    def test_shapes_before_and_after_the_fusion(self, k, streams):
        encoder = self._encoder(k)
        x = torch.randn(2, 4, 3, 32, 32)
        tokens, taps = encoder.encode(x, (3, 6, 9))
        assert torch.equal(tokens, encoder(x))
        assert list(taps) == [3, 6, 9]
        T = BASE_PREFIX_LEN + 4
        assert [tuple(t.shape) for t in taps.values()] == [
            (2, 3, m, T, encoder.feat_dim) for m in streams
        ]

    def test_the_tap_at_the_fusion_depth_is_the_fusion_output(self):
        encoder = self._encoder(6)
        seen = {}
        encoder.fusion.register_forward_hook(
            lambda _m, _args, out: seen.setdefault("fused", out)
        )
        _, taps = encoder.encode(torch.randn(1, 4, 1, 32, 32), (6,))
        assert torch.equal(taps[6][0, 0, 0], seen["fused"][0])

    def test_the_last_tap_before_the_norm_gives_the_output(self):
        encoder = self._encoder(6)
        x = torch.randn(1, 4, 1, 32, 32)
        tokens, taps = encoder.encode(x, (12,))
        assert torch.allclose(encoder._dino.norm(taps[12]), tokens, atol=1e-6)

    def test_no_taps_with_continuous_fusion(self):
        cfg = Encoder(
            backbone="dino_small",
            fusion_depth=None,
            finetune=Frozen(),
            continuous_fusion=True,
        )
        encoder = McDINOEncoder(cfg, ["a", "b"])
        with pytest.raises(ValueError, match="Taps are not available"):
            encoder.encode(torch.randn(1, 2, 1, 32, 32), (3,))

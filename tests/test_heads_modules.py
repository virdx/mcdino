"""Unit tests of the head modules, without a backbone."""

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from mcdino.config import (
    ClsHead,
    Encoder,
    McDINOConfig,
    TaskBuildContext,
    UNetSegHead,
)

B, D, M, N_PREFIX, F = 2, 4, 3, 5, 16
CTX = TaskBuildContext(
    patch_size=16,
    n_prefix=N_PREFIX,
    num_input_channels=M,
    num_blocks=12,
    fusion_depth=6,
)


def _tokens(n_patches: int = 4, m: int = M) -> torch.Tensor:
    return torch.randn(B, D, m, N_PREFIX + n_patches, F)


class TestClsHead:
    def test_output_key_defaults_to_logits(self):
        assert ClsHead(num_classes=2).output_keys() == ("logits",)
        assert ClsHead(output_key="pcr_logits", num_classes=2).output_keys() == (
            "pcr_logits",
        )

    def test_module_emits_the_declared_key(self):
        module = ClsHead(output_key="grade_logits", num_classes=5).build(F, CTX)
        out = module(_tokens())
        assert set(out) == {"grade_logits"}
        assert out["grade_logits"].shape == (B, 5)

    def test_mean_pooling_is_one_linear_layer_on_the_class_token(self):
        """Paper: a linear layer on the class token, no hidden layer."""
        module = ClsHead(num_classes=5, depth_pooling="mean").build(F, CTX)
        assert sum(p.numel() for p in module.parameters()) == F * 5 + 5
        x = _tokens()
        cls = x[:, :, :, 0, :].mean(dim=(1, 2))  # class token; mean over D and M
        linear = module.classifier[-1]
        expected = cls @ linear.weight.T + linear.bias
        assert torch.allclose(module(x)["logits"], expected, atol=1e-6)

    def test_attention_pooling_is_the_default_and_adds_parameters(self):
        head = ClsHead(num_classes=5)
        assert head.depth_pooling == "attention"
        module = head.build(F, CTX)
        assert module.pool is not None
        assert module(_tokens())["logits"].shape == (B, 5)

    def test_attention_pooling_weights_the_slices(self):
        """A constant volume pools to the slice value, for any weights."""
        module = ClsHead(num_classes=5).build(F, CTX)
        x = _tokens()
        x[:] = x[:, :1]  # all slices equal
        mean_module = ClsHead(num_classes=5, depth_pooling="mean").build(F, CTX)
        mean_module.load_state_dict(module.state_dict(), strict=False)
        assert torch.allclose(module(x)["logits"], mean_module(x)["logits"], atol=1e-5)

    def test_dropout_and_mlp_are_off_by_default(self):
        head = ClsHead(num_classes=5)
        assert (head.dropout, head.mlp_hidden, head.num_regions) == (0.0, None, None)
        module = ClsHead(num_classes=5, dropout=0.2, mlp_hidden=32).build(F, CTX)
        widths = [m.out_features for m in module.modules() if isinstance(m, nn.Linear)]
        assert widths[-2:] == [32, 5]
        assert any(isinstance(m, nn.Dropout) and m.p == 0.2 for m in module.modules())

    def test_wrong_rank_rejected(self):
        module = ClsHead(num_classes=5).build(F, CTX)
        with pytest.raises(ValueError, match=r"ClsHead expects \(B, D, M, T, F\)"):
            module(torch.randn(B, F))

    def test_duplicate_output_keys_fail_at_config_time(self):
        """Two cls heads with the default key both write ``logits``."""
        with pytest.raises(ValidationError, match="output key 'logits'"):
            McDINOConfig(
                encoder=Encoder(backbone="dino_small", fusion_depth=0),
                channels=["t2", "dwi", "adc"],
                tasks={
                    "cls_a": ClsHead(num_classes=2),
                    "cls_b": ClsHead(num_classes=3),
                },
            )

    def test_duplicate_seg_keys_fail_at_config_time(self):
        with pytest.raises(ValidationError, match="lesion_segmentation"):
            McDINOConfig(
                encoder=Encoder(backbone="dino_small", fusion_depth=0),
                channels=["t2", "dwi", "adc"],
                tasks={
                    "a": UNetSegHead(output_key="lesion_segmentation", num_classes=3),
                    "b": UNetSegHead(output_key="lesion_segmentation", num_classes=3),
                },
            )


class TestSegHead:
    """The U-Net head: skip encoder, ViT skips, decoder, deep supervision."""

    GRID_HW = (2, 2)  # a 32 x 32 image
    TAPS = (3, 6, 9)  # L/4, L/2, 3L/4 for L = 12

    def _head(self, **kwargs):
        return UNetSegHead(output_key="t_segmentation", num_classes=4, **kwargs).build(
            F, CTX
        )

    def _inputs(self, depth: int = D):
        tokens = torch.randn(B, depth, 1, N_PREFIX + 4, F)
        volume = torch.randn(B, M, depth, 32, 32)
        # before the fusion at k = 6 a block has M streams, from it on one
        taps = {
            layer: torch.randn(B, depth, M if layer < 6 else 1, N_PREFIX + 4, F)
            for layer in self.TAPS
        }
        return tokens, volume, taps

    def test_default_taps_are_at_the_quarters_of_the_backbone(self):
        assert self._head().tap_layers == self.TAPS
        assert self._head(vit_skip_layers=(2, 4, 8)).tap_layers == (2, 4, 8)

    def test_output_and_deep_supervision(self):
        head = self._head()
        tokens, volume, taps = self._inputs()
        out = head.train()(tokens, grid_hw=self.GRID_HW, volume=volume, taps=taps)
        assert out["t_segmentation"].shape == (B, 4, D, 32, 32)
        sizes = [out[f"t_segmentation_ds{i}"].shape[-1] for i in (1, 2, 3)]
        assert sizes == [16, 8, 4]
        out = head.eval()(tokens, grid_hw=self.GRID_HW, volume=volume, taps=taps)
        assert set(out) == {"t_segmentation"}

    def test_only_taps_before_the_fusion_have_a_reducer(self):
        head = self._head()
        assert set(head.vit_skips.reducers) == {"0"}  # block 3 < k = 6
        assert head.vit_skips.reducers["0"].in_channels == M * F

    def test_every_input_reaches_the_output(self):
        head = self._head().eval()
        tokens, volume, taps = self._inputs(depth=1)
        kwargs = dict(grid_hw=self.GRID_HW, volume=volume, taps=taps)
        base = head(tokens, **kwargs)["t_segmentation"]
        changed = [
            dict(kwargs, volume=volume + 1.0),
            *[dict(kwargs, taps=taps | {k: taps[k] + 1.0}) for k in self.TAPS],
        ]
        assert not torch.allclose(base, head(tokens + 1.0, **kwargs)["t_segmentation"])
        for other in changed:
            assert not torch.allclose(base, head(tokens, **other)["t_segmentation"])

    def test_prefix_tokens_are_not_decoded(self):
        head = self._head().eval()
        tokens, volume, taps = self._inputs(depth=1)
        other = tokens.clone()
        other[:, :, :, :N_PREFIX] += 5.0
        kwargs = dict(grid_hw=self.GRID_HW, volume=volume, taps=taps)
        assert torch.equal(
            head(tokens, **kwargs)["t_segmentation"],
            head(other, **kwargs)["t_segmentation"],
        )

    def test_bad_inputs_are_rejected(self):
        head = self._head()
        tokens, volume, taps = self._inputs()
        with pytest.raises(ValueError, match="needs the patch grid"):
            head(tokens, grid_hw=self.GRID_HW, volume=volume)
        with pytest.raises(ValueError, match="fused tokens"):
            head(
                tokens.expand(-1, -1, M, -1, -1),
                grid_hw=self.GRID_HW,
                volume=volume,
                taps=taps,
            )
        with pytest.raises(ValueError, match="patch tokens"):
            head(tokens, grid_hw=(3, 3), volume=volume, taps=taps)

    def test_bad_configs_are_rejected(self):
        no_fusion = CTX.model_copy(update={"fusion_depth": None})
        with pytest.raises(ValueError, match="needs fused tokens"):
            UNetSegHead(output_key="t_segmentation", num_classes=2).build(F, no_fusion)
        with pytest.raises(ValueError, match="vit_skip_layers must be"):
            self._head(vit_skip_layers=(6, 12))  # 12 is the last block
        with pytest.raises(ValueError, match="one width per level"):
            self._head(skip_channels=(32, 64), skip_blocks=(1, 1))


class TestRegionPooling:
    """``num_regions``: one prediction per region of a label map."""

    GRID_HW = (2, 2)  # 32 x 32 image, 4 patches per slice

    def _head(self, **kwargs):
        return ClsHead(num_classes=3, num_regions=2, pooling_hidden=8, **kwargs).build(
            F, CTX
        )

    def _mask(self) -> torch.Tensor:
        mask = torch.zeros(B, D, 32, 32, dtype=torch.long)
        mask[:, :, :, :16] = 1  # left half
        mask[:, :, :, 16:] = 2  # right half
        return mask

    def test_one_prediction_per_region(self):
        out = self._head()(_tokens(n_patches=4), region_mask=self._mask())
        assert out["logits"].shape == (B, 2, 3)

    def test_a_region_uses_only_its_own_patches(self):
        head = self._head().eval()
        x = _tokens(n_patches=4)
        changed = x.clone()
        # patches 1 and 3 (the right column) of every slice and modality
        changed[:, :, :, [N_PREFIX + 1, N_PREFIX + 3]] += 5.0
        a = head(x, region_mask=self._mask())["logits"]
        b = head(changed, region_mask=self._mask())["logits"]
        assert torch.equal(a[:, 0], b[:, 0])  # left region: not changed
        assert not torch.allclose(a[:, 1], b[:, 1])

    def test_prefix_tokens_are_not_pooled(self):
        head = self._head().eval()
        x = _tokens(n_patches=4)
        changed = x.clone()
        changed[:, :, :, :N_PREFIX] += 5.0
        mask = self._mask()
        assert torch.equal(
            head(x, region_mask=mask)["logits"],
            head(changed, region_mask=mask)["logits"],
        )

    def test_an_absent_region_pools_to_zero(self):
        head = self._head().eval()
        mask = self._mask()
        mask[mask == 2] = 0
        out = head(_tokens(n_patches=4), region_mask=mask)["logits"]
        assert torch.allclose(out[:, 1], head.classifier(torch.zeros(F)).expand(B, 3))

    def test_a_patch_with_one_pixel_of_a_region_belongs_to_it(self):
        from mcdino.heads.classification import region_token_mask

        mask = torch.zeros(1, 1, 32, 32, dtype=torch.long)
        mask[0, 0, 0, 0] = 1
        mask[0, 0, 31, 31] = 2
        keep = region_token_mask(mask, patch_size=16, num_regions=2)
        assert keep.shape == (1, 1, 2, 4)
        assert keep[0, 0].tolist() == [
            [True, False, False, False],
            [False, False, False, True],
        ]

    def test_the_mask_is_required_and_must_fit(self):
        head = self._head()
        with pytest.raises(ValueError, match="needs the region_mask"):
            head(_tokens(n_patches=4))
        with pytest.raises(ValueError, match="does not match"):
            head(_tokens(n_patches=4), region_mask=torch.zeros(B, D, 64, 64).long())


class TestSeveralOutputs:
    """``num_outputs``: several predictions from the class token."""

    def test_one_prediction_per_output(self):
        head = ClsHead(num_classes=3, num_outputs=5, depth_pooling="mean")
        assert head.build(F, CTX)(_tokens())["logits"].shape == (B, 5, 3)

    def test_only_the_class_token_is_used(self):
        head = ClsHead(num_classes=3, num_outputs=5, depth_pooling="mean")
        module = head.build(F, CTX).eval()
        x = _tokens()
        changed = x.clone()
        changed[..., 1:, :] += 5.0
        assert torch.equal(module(x)["logits"], module(changed)["logits"])

    def test_not_with_regions(self):
        with pytest.raises(ValidationError, match="not both"):
            ClsHead(num_classes=3, num_outputs=5, num_regions=2)

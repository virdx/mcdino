"""Self-configuration: the paper recipe from the facts of a dataset."""

import pytest
import torch

from mcdino import McDINO, config_from_sample, default_config
from mcdino.config import ClsHead, ConcatLinear, LoRA, UNetSegHead


class TestDefaultConfig:
    @pytest.mark.parametrize(
        "backbone,k", [("dino_small", 6), ("dino_base", 6), ("dino_large", 12)]
    )
    def test_fusion_depth_is_half_the_backbone(self, backbone, k):
        cfg = default_config(
            channels=4, spatial_dims=3, task="cls", num_classes=2, backbone=backbone
        )
        assert cfg.encoder.fusion_depth == k

    def test_turbo_is_the_small_backbone_and_off_by_default(self):
        facts = dict(channels=4, spatial_dims=2, task="cls", num_classes=2)
        default, turbo = default_config(**facts), default_config(**facts, turbo=True)
        assert default.encoder.backbone == "dino_large"
        assert (turbo.encoder.backbone, turbo.encoder.fusion_depth) == ("dino_small", 6)
        # Nothing else changes.
        assert turbo.encoder.model_dump(exclude={"backbone", "fusion_depth"}) == (
            default.encoder.model_dump(exclude={"backbone", "fusion_depth"})
        )
        assert turbo.tasks == default.tasks
        with pytest.raises(ValueError, match="turbo or backbone"):
            default_config(**facts, turbo=True, backbone="dino_base")
        sample = torch.zeros(4, 32, 32), torch.tensor(1)
        cfg = config_from_sample(*sample, num_classes=2, turbo=True)
        assert cfg.encoder.backbone == "dino_small"

    def test_recipe_fields(self):
        cfg = default_config(channels=8, spatial_dims=2, task="cls", num_classes=5)
        enc = cfg.encoder
        assert enc.backbone == "dino_large"
        assert enc.fusion == ConcatLinear()
        assert enc.continuous_fusion is False
        assert isinstance(enc.finetune, LoRA)
        assert (enc.finetune.r, enc.finetune.lora_alpha) == (8, 16)
        assert enc.finetune.lora_dropout == 0.0
        assert enc.finetune.target_modules == [
            "k_proj",
            "q_proj",
            "v_proj",
            "up_proj",
            "down_proj",
        ]
        assert cfg.channels == [f"ch{i}" for i in range(8)]

    def test_channel_names_are_kept(self):
        cfg = default_config(
            channels=["t2", "adc", "dwi"], spatial_dims=3, task="cls", num_classes=2
        )
        assert cfg.channels == ["t2", "adc", "dwi"]

    @pytest.mark.parametrize("dims,mode", [(3, "attention"), (2, "mean")])
    def test_classification_pools_slices_only_in_3d(self, dims, mode):
        cfg = default_config(channels=3, spatial_dims=dims, task="cls", num_classes=2)
        head = cfg.tasks["cls"]
        assert isinstance(head, ClsHead)
        assert head.depth_pooling == mode

    @pytest.mark.parametrize("dims", [2, 3])
    def test_segmentation_uses_the_unet_head(self, dims):
        cfg = default_config(channels=3, spatial_dims=dims, task="seg", num_classes=4)
        head = cfg.tasks["seg"]
        assert isinstance(head, UNetSegHead)
        assert head.vit_skip_layers is None  # L/4, L/2, 3L/4
        assert head.num_classes == 4

    def test_one_channel_is_rejected(self):
        with pytest.raises(ValueError, match="two or more channels"):
            default_config(channels=1, spatial_dims=2, task="cls", num_classes=2)

    def test_bad_arguments_are_rejected(self):
        with pytest.raises(ValueError, match="spatial_dims"):
            default_config(channels=3, spatial_dims=4, task="cls", num_classes=2)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="task must be"):
            default_config(channels=3, spatial_dims=2, task="det", num_classes=2)  # type: ignore[arg-type]


class TestConfigFromSample:
    @pytest.mark.parametrize(
        "image,target,task,mode",
        [
            ((5, 32, 32), (), "cls", "mean"),  # 2D, class index
            ((5, 32, 32), (19,), "cls", "mean"),  # 2D, multi-label vector
            ((3, 4, 32, 32), (), "cls", "attention"),  # 3D, class index
            ((5, 32, 32), (32, 32), "seg", None),  # 2D mask
            ((3, 4, 32, 32), (4, 32, 32), "seg", None),  # 3D mask
            ((3, 4, 32, 32), (1, 4, 32, 32), "seg", None),  # mask with channel axis
        ],
    )
    def test_reads_channels_dims_and_task(self, image, target, task, mode):
        cfg = config_from_sample(torch.zeros(image), torch.zeros(target), num_classes=3)
        assert len(cfg.channels) == image[0]
        assert list(cfg.tasks) == [task]
        if mode is not None:
            assert cfg.tasks["cls"].depth_pooling == mode  # type: ignore[union-attr]

    def test_a_class_index_can_be_a_python_int(self):
        cfg = config_from_sample(torch.zeros(3, 32, 32), 1, num_classes=3)
        assert list(cfg.tasks) == ["cls"]

    def test_a_batch_axis_is_rejected(self):
        with pytest.raises(ValueError, match="without a batch axis"):
            config_from_sample(
                torch.zeros(2, 3, 4, 32, 32), torch.zeros(2), num_classes=2
            )

    def test_wrong_number_of_channel_names_is_rejected(self):
        with pytest.raises(ValueError, match="channel names"):
            config_from_sample(
                torch.zeros(3, 32, 32),
                torch.zeros(()),
                num_classes=2,
                channels=["a", "b"],
            )


class TestBuiltModels:
    """The configs build and run. ``dino_small`` keeps the test light."""

    @pytest.mark.parametrize(
        "image,target,key,out_shape",
        [
            ((6, 32, 32), (), "logits", (2, 3)),
            ((4, 3, 32, 32), (), "logits", (2, 3)),
            ((6, 32, 32), (32, 32), "mask_segmentation", (2, 3, 32, 32)),
            ((4, 3, 32, 32), (3, 32, 32), "mask_segmentation", (2, 3, 3, 32, 32)),
        ],
    )
    def test_forward_shapes(self, image, target, key, out_shape):
        cfg = config_from_sample(
            torch.zeros(image),
            torch.zeros(target),
            num_classes=3,
            backbone="dino_small",
        )
        model = McDINO(cfg).eval()
        with torch.no_grad():
            out = model(torch.randn(2, *image))
        assert set(out) == {key}
        assert out[key].shape == out_shape


def test_lora_defaults_are_the_paper_recipe():
    lora = LoRA()
    assert (lora.r, lora.lora_alpha, lora.lora_dropout) == (8, 16, 0.0)
    assert lora.target_modules == ["k_proj", "q_proj", "v_proj", "up_proj", "down_proj"]
    assert (
        default_config(
            channels=3, spatial_dims=2, task="cls", num_classes=2
        ).encoder.finetune
        == lora
    )

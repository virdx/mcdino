"""Smoke tests for the training loop on a toy dataset (fake backbone, CPU)."""

from unittest.mock import patch

import pytest
import torch
from lightning.pytorch.callbacks import Callback
from torch.utils.data import Dataset
from torchmetrics.classification import MulticlassAUROC

from mcdino import config_from_sample, default_config
from mcdino.config import ClsHead, TrainConfig
from mcdino.losses import (
    classification_loss,
    deep_supervision_loss,
    segmentation_loss,
)
from mcdino.optim import OptimizerConfig
from mcdino.train import (
    McDINOModule,
    evaluate,
    fit,
    predict,
    warmup_cosine,
    zscore_per_channel,
)

N_CLASSES = 3


class ToyDataset(Dataset):
    """Random images with random targets, in the dataset contract of the loop.

    ``image_shape`` is ``(C, H, W)`` or ``(C, D, H, W)``. ``target`` is
    ``"index"`` (class index), ``"multilabel"`` (float vector) or ``"mask"``.
    """

    def __init__(self, image_shape, target: str, n: int = 4, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, *image_shape, generator=g)
        if target == "index":
            self.targets = torch.randint(0, N_CLASSES, (n,), generator=g)
        elif target == "multilabel":
            self.targets = torch.randint(0, 2, (n, N_CLASSES), generator=g).float()
        else:
            self.targets = torch.randint(
                0, N_CLASSES, (n, *image_shape[1:]), generator=g
            )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        return self.images[i], self.targets[i]


def _train_config(tmp_path, **overrides) -> TrainConfig:
    values = {
        "epochs": 1,
        "batch_size": 2,
        "warmup_steps": 1,
        "num_workers": 0,
        "precision": "32-true",
        "out_dir": str(tmp_path),
    }
    return TrainConfig(**(values | overrides))


def _fit(tmp_path, dataset, val=None, **overrides):
    config = config_from_sample(
        *dataset[0], num_classes=N_CLASSES, backbone="dino_small"
    )
    return fit(
        config,
        dataset,
        val,
        train_config=_train_config(tmp_path, **overrides),
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


class TestFitReturnsTheBestWeights:
    def test_the_module_has_the_weights_of_best_ckpt(self, tmp_path):
        class FirstEpochIsBest(Callback):
            def on_validation_epoch_end(self, trainer, pl_module):
                pl_module.log("score", -float(trainer.current_epoch))

        dataset = ToyDataset((4, 32, 32), "index")
        config = config_from_sample(
            *dataset[0], num_classes=N_CLASSES, backbone="dino_small"
        )
        module = fit(
            config,
            dataset,
            ToyDataset((4, 32, 32), "index", seed=1),
            train_config=_train_config(
                tmp_path, epochs=3, monitor="score", monitor_mode="max"
            ),
            callbacks=[FirstEpochIsBest()],
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        best = torch.load(tmp_path / "best.ckpt", weights_only=True)["state_dict"]
        last = torch.load(tmp_path / "last.ckpt", weights_only=True)["state_dict"]
        steps = torch.load(tmp_path / "last.ckpt", weights_only=True)["global_step"]
        assert steps == module.trainer.global_step  # last.ckpt is the last epoch
        assert any(not torch.equal(best[n], last[n]) for n in best)
        state = module.state_dict()
        assert all(torch.equal(state[n], best[n]) for n in best)


class TestMetricsGetProbabilities:
    def test_logits_inside_0_1_are_normalized(self):
        # torchmetrics takes values inside [0, 1] as probabilities as they are.
        cfg = default_config(
            channels=3, spatial_dims=2, task="cls", num_classes=3, backbone="dino_small"
        )
        module = McDINOModule(model=cfg.model_dump())
        g = torch.Generator().manual_seed(0)
        logits = torch.rand(64, 3, generator=g)
        target = torch.randint(0, 3, (64,), generator=g)
        module._update_metrics({"logits": logits}, target, "val")
        auroc = module.metrics["val/cls"].compute()["auroc"]
        assert torch.isclose(auroc, MulticlassAUROC(3)(logits.softmax(-1), target))
        assert not torch.isclose(auroc, MulticlassAUROC(3)(logits, target))


class TestSmokeTrain:
    @pytest.mark.parametrize(
        "image_shape,target",
        [
            ((4, 32, 32), "index"),
            ((4, 32, 32), "multilabel"),
            ((3, 2, 32, 32), "index"),
            ((4, 32, 32), "mask"),
            ((3, 2, 32, 32), "mask"),
        ],
        ids=["cls2d", "multilabel2d", "cls3d", "seg2d", "seg3d"],
    )
    def test_one_epoch_changes_the_trained_weights_only(
        self, tmp_path, image_shape, target
    ):
        dataset = ToyDataset(image_shape, target)
        module = _fit(
            tmp_path, dataset, ToyDataset(image_shape, target, seed=1), ema_decay=0.9
        )

        assert module.trainer.global_step == 2
        assert torch.isfinite(module.trainer.callback_metrics["val/loss"])

        # ``fit`` seeds with ``TrainConfig.seed`` (0) before it builds the
        # module, so a module built under the same seed is its initial state.
        torch.manual_seed(0)
        initial = McDINOModule(
            model=module.model_config.model_dump(),
            train=module.train_config.model_dump(),
        ).state_dict()
        trained = module.state_dict()
        trainable = {n for n, p in module.named_parameters() if p.requires_grad}
        ema = {"ema_" + n for n in trainable}
        frozen = set(trained) - trainable - ema
        assert trainable and frozen
        assert all(torch.equal(initial[n], trained[n]) for n in frozen)
        assert any(not torch.equal(initial[n], trained[n]) for n in trainable)
        assert any(not torch.equal(initial[n], trained[n]) for n in ema)

    def test_the_ema_moves_towards_the_trained_weights(self, tmp_path):
        # One optimizer step: the warm-up gives the decay (1 + 1) / (10 + 1),
        # which is below the configured 0.5.
        dataset = ToyDataset((4, 32, 32), "index", n=2)
        module = _fit(tmp_path, dataset, ema_decay=0.5)
        assert module.trainer.global_step == 1
        torch.manual_seed(0)
        initial = McDINOModule(model=module.model_config.model_dump()).state_dict()
        trained = module.state_dict()
        for n, p in module.model.named_parameters():
            if p.requires_grad:
                expected = torch.lerp(
                    initial[f"model.{n}"], trained[f"model.{n}"], 1 - 2 / 11
                )
                assert torch.allclose(trained[f"ema_model.{n}"], expected, atol=1e-6)

    def test_the_ema_updates_once_per_optimizer_step(self, tmp_path, monkeypatch):
        # 8 batches of 1, accumulated by 4: two optimizer steps, two updates.
        steps = []
        optimizer_step = McDINOModule.optimizer_step

        def counted(self, *args, **kwargs):
            steps.append(self.trainer.global_step)
            optimizer_step(self, *args, **kwargs)

        monkeypatch.setattr(McDINOModule, "optimizer_step", counted)
        dataset = ToyDataset((4, 32, 32), "index", n=8)
        config = config_from_sample(
            *dataset[0], num_classes=N_CLASSES, backbone="dino_small"
        )
        fit(
            config,
            dataset,
            train_config=_train_config(tmp_path, batch_size=1),
            accumulate_grad_batches=4,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        assert steps == [0, 1]

    def test_multi_task_takes_a_dict_of_targets(self, tmp_path):
        class Both(Dataset):
            def __init__(self):
                self.seg = ToyDataset((3, 2, 32, 32), "mask")
                self.cls = ToyDataset((3, 2, 32, 32), "index")

            def __len__(self):
                return len(self.seg)

            def __getitem__(self, i):
                return self.seg[i][0], {"seg": self.seg[i][1], "cls": self.cls[i][1]}

        seg_cfg = default_config(
            channels=3,
            spatial_dims=3,
            task="seg",
            num_classes=N_CLASSES,
            backbone="dino_small",
        )
        cls_cfg = default_config(
            channels=3,
            spatial_dims=3,
            task="cls",
            num_classes=N_CLASSES,
            backbone="dino_small",
        )
        config = seg_cfg.model_copy(
            update={"tasks": {**seg_cfg.tasks, **cls_cfg.tasks}}
        )
        module = fit(
            config,
            Both(),
            train_config=_train_config(tmp_path),
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        assert module.trainer.global_step == 2

    def test_a_single_target_for_a_multi_task_model_is_rejected(self):
        cfg = default_config(
            channels=3,
            spatial_dims=2,
            task="cls",
            num_classes=N_CLASSES,
            backbone="dino_small",
        )
        second = ClsHead(num_classes=2, output_key="other_logits", depth_pooling="mean")
        cfg = cfg.model_copy(update={"tasks": {**cfg.tasks, "other": second}})
        module = McDINOModule(model=cfg.model_dump())
        out = module(torch.randn(2, 3, 32, 32))
        with pytest.raises(ValueError, match="dict of targets"):
            module.compute_loss(out, torch.zeros(2, dtype=torch.long))


class TestCheckpoint:
    def test_checkpoint_holds_only_trained_tensors_and_reloads(self, tmp_path):
        dataset = ToyDataset((4, 32, 32), "index")
        module = _fit(tmp_path, dataset, ema_decay=0.9)
        ckpt = torch.load(tmp_path / "last.ckpt", weights_only=False)
        trainable = {n for n, p in module.named_parameters() if p.requires_grad}
        trained = trainable | {"ema_" + n for n in trainable}  # and their EMA
        assert set(ckpt["state_dict"]) == trained
        assert not any("lora_" not in k and "_backbone" in k for k in trainable)

        loaded = McDINOModule.load_from_checkpoint(
            tmp_path / "last.ckpt", map_location="cpu"
        )
        for name in trained:
            assert torch.equal(loaded.state_dict()[name], module.state_dict()[name])
        assert loaded.model_config == module.model_config
        assert loaded.optimizer_config == OptimizerConfig()

    def test_best_checkpoint_needs_a_validation_set(self, tmp_path):
        dataset = ToyDataset((4, 32, 32), "index")
        _fit(tmp_path / "a", dataset)
        assert (tmp_path / "a" / "last.ckpt").exists()
        assert not (tmp_path / "a" / "best.ckpt").exists()
        _fit(tmp_path / "b", dataset, ToyDataset((4, 32, 32), "index", seed=1))
        assert (tmp_path / "b" / "best.ckpt").exists()
        assert (tmp_path / "b" / "last.ckpt").exists()


class TestOptimizerWiring:
    def test_muon_and_adamw_groups_follow_the_schedule(self, tmp_path):
        module = _fit(tmp_path, ToyDataset((4, 32, 32), "index"), warmup_steps=0)
        optimizer = module.trainer.optimizers[0]
        names = {g["name"] for g in optimizer.param_groups}
        assert names == {"muon", "adamw", "adamw_no_decay"}
        # Two steps of two: the cosine has reached its floor.
        assert all(
            g["lr"] == pytest.approx(5e-4 * 0.01) for g in optimizer.param_groups
        )


class TestPieces:
    def test_warmup_cosine(self):
        assert warmup_cosine(0, 100, 10, 0.01) == pytest.approx(0.1)
        assert warmup_cosine(9, 100, 10, 0.01) == pytest.approx(1.0)
        assert warmup_cosine(10, 100, 10, 0.01) == pytest.approx(1.0)
        assert warmup_cosine(55, 100, 10, 0.01) == pytest.approx(0.505)
        assert warmup_cosine(100, 100, 10, 0.01) == pytest.approx(0.01)
        assert warmup_cosine(500, 100, 10, 0.01) == pytest.approx(0.01)

    @pytest.mark.parametrize("shape", [(2, 3, 8, 8), (2, 3, 4, 8, 8)])
    def test_zscore_per_channel(self, shape):
        x = torch.randn(shape) * 7 + 3
        z = zscore_per_channel(x)
        dims = tuple(range(2, x.ndim))
        assert torch.allclose(z.mean(dim=dims), torch.zeros(shape[:2]), atol=1e-5)
        assert torch.allclose(z.std(dim=dims), torch.ones(shape[:2]), atol=1e-4)

    def test_classification_loss_picks_by_target_type(self):
        logits = torch.randn(4, N_CLASSES)
        index = torch.tensor([0, 1, 2, 1])
        assert torch.equal(
            classification_loss(logits, index),
            torch.nn.functional.cross_entropy(logits, index),
        )
        multi = torch.randint(0, 2, (4, N_CLASSES)).float()
        assert torch.equal(
            classification_loss(logits, multi),
            torch.nn.functional.binary_cross_entropy_with_logits(logits, multi),
        )
        with pytest.raises(ValueError, match="multi-label"):
            classification_loss(logits, torch.zeros(4))

    def test_segmentation_loss(self):
        target = torch.randint(0, N_CLASSES, (2, 8, 8))
        perfect = torch.nn.functional.one_hot(target, N_CLASSES).movedim(-1, 1) * 50.0
        assert segmentation_loss(perfect, target).item() < 1e-3
        random = torch.randn(2, N_CLASSES, 8, 8)
        assert segmentation_loss(random, target).item() > 0.5
        # A channel axis on the mask is accepted; 3D works the same way.
        assert torch.equal(
            segmentation_loss(random, target),
            segmentation_loss(random, target.unsqueeze(1)),
        )
        vol = torch.randn(2, N_CLASSES, 3, 8, 8)
        assert torch.isfinite(
            segmentation_loss(vol, torch.randint(0, N_CLASSES, (2, 3, 8, 8)))
        )
        with pytest.raises(ValueError, match="does not match"):
            segmentation_loss(random, torch.zeros(2, 4, 4, dtype=torch.long))


class TestEvaluateAndPredict:
    KW = dict(accelerator="cpu", devices=1, enable_progress_bar=False)

    @pytest.mark.parametrize(
        "image_shape,target,names",
        [
            ((4, 32, 32), "index", {"accuracy", "auroc", "f1"}),
            ((4, 32, 32), "multilabel", {"ap", "auroc"}),
            ((3, 2, 32, 32), "mask", {"dice", "miou"}),
        ],
        ids=["cls", "multilabel", "seg"],
    )
    def test_metrics_per_task_type(self, tmp_path, image_shape, target, names):
        dataset = ToyDataset(image_shape, target)
        module = _fit(
            tmp_path, dataset, ToyDataset(image_shape, target, seed=1), ema_decay=0.9
        )
        task = "seg" if target == "mask" else "cls"
        logged = module.trainer.callback_metrics
        for stage in ("val", "val_ema"):
            assert {f"{stage}/{task}/{n}" for n in names} <= set(logged)

        result = evaluate(module, dataset, **self.KW)
        assert set(result) == {
            f"{stage}/{key}"
            for stage in ("test", "test_ema")
            for key in ["loss", *(f"{task}/{n}" for n in names)]
        }
        assert all(0.0 <= result[f"test_ema/{task}/{n}"] <= 1.0 for n in names)

    def test_predict_returns_the_ema_logits_of_the_whole_dataset(self, tmp_path):
        dataset = ToyDataset((4, 32, 32), "index")
        module = _fit(tmp_path, dataset, ema_decay=0.9)
        out = predict(module, dataset, **self.KW)
        assert out["logits"].shape == (len(dataset), N_CLASSES)
        module.eval()
        images = torch.stack([dataset[i][0] for i in range(len(dataset))])
        with torch.no_grad():
            direct = module(images, ema=True)
        assert torch.allclose(out["logits"], direct["logits"], atol=1e-5)

    def test_best_checkpoint_follows_the_monitored_metric(self, tmp_path):
        dataset = ToyDataset((4, 32, 32), "index")
        module = _fit(
            tmp_path,
            dataset,
            ToyDataset((4, 32, 32), "index", seed=1),
            monitor="val/cls/accuracy",
            monitor_mode="max",
        )
        checkpoint = module.trainer.checkpoint_callback
        assert checkpoint.monitor == "val/cls/accuracy"
        assert (tmp_path / "best.ckpt").exists()

    def test_accuracy_is_right_on_a_known_case(self):
        cfg = default_config(
            channels=3, spatial_dims=2, task="cls", num_classes=3, backbone="dino_small"
        )
        module = McDINOModule(model=cfg.model_dump())
        logits = torch.tensor([[5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0], [5.0, 0, 0]])
        module._update_metrics({"logits": logits}, torch.tensor([0, 1, 2, 1]), "val")
        assert module.metrics["val/cls"].compute()["accuracy"].item() == 0.75


class TestRegions:
    def test_train_and_evaluate_with_a_region_mask(self, tmp_path):
        class Regions(Dataset):
            def __init__(self, seed: int = 0):
                g = torch.Generator().manual_seed(seed)
                self.images = torch.randn(8, 3, 2, 32, 32, generator=g)
                self.targets = torch.randint(0, N_CLASSES, (8, 2), generator=g)
                self.mask = torch.zeros(2, 32, 32, dtype=torch.long)
                self.mask[:, :, :16], self.mask[:, :, 16:] = 1, 2

            def __len__(self):
                return len(self.images)

            def __getitem__(self, i):
                return {
                    "image": self.images[i],
                    "region_mask": self.mask,
                }, self.targets[i]

        config = default_config(
            channels=3,
            spatial_dims=3,
            task="cls",
            num_classes=N_CLASSES,
            backbone="dino_small",
        )
        head = config.tasks["cls"].model_copy(update={"num_regions": 2})
        config = config.model_copy(update={"tasks": {"cls": head}})
        kwargs = dict(accelerator="cpu", devices=1, enable_progress_bar=False)
        module = fit(
            config,
            Regions(),
            Regions(seed=1),
            train_config=_train_config(tmp_path),
            logger=False,
            enable_model_summary=False,
            **kwargs,
        )
        assert "val/cls/accuracy" in module.trainer.callback_metrics
        assert 0.0 <= evaluate(module, Regions(), **kwargs)["test/cls/accuracy"] <= 1.0
        assert predict(module, Regions(), **kwargs)["logits"].shape == (8, 2, N_CLASSES)


class TestEmaIsOptional:
    """The EMA is on by default (paper recipe); ``ema_decay=None`` removes it."""

    KW = dict(accelerator="cpu", devices=1, enable_progress_bar=False)

    def test_defaults(self):
        assert TrainConfig().ema_decay == 0.999
        assert TrainConfig().monitor is None

    def test_without_an_ema_the_trained_weights_are_used(self, tmp_path):
        dataset = ToyDataset((4, 32, 32), "index")
        module = _fit(
            tmp_path,
            dataset,
            ToyDataset((4, 32, 32), "index", seed=1),
            ema_decay=None,
        )
        assert module.trainer.checkpoint_callback.monitor == "val/loss"
        assert module.ema_model is None
        assert not any(k.startswith("ema_model") for k in module.state_dict())
        ckpt = torch.load(tmp_path / "best.ckpt", weights_only=False)
        assert not any(k.startswith("ema_model") for k in ckpt["state_dict"])

        assert not any(k.startswith("val_ema") for k in module.trainer.callback_metrics)
        result = evaluate(module, dataset, **self.KW)
        assert result and all(k.startswith("test/") for k in result)

        module.eval()
        images = torch.stack([dataset[i][0] for i in range(len(dataset))])
        with torch.no_grad():
            direct = module(images)["logits"]
        out = predict(module, dataset, **self.KW)["logits"]
        assert torch.allclose(out, direct, atol=1e-5)
        with pytest.raises(ValueError, match="No EMA weights"):
            module(images, ema=True)

    def test_the_ema_copies_only_the_trained_weights(self):
        cfg = default_config(
            channels=4, spatial_dims=2, task="cls", num_classes=3, backbone="dino_small"
        )
        module = McDINOModule(
            model=cfg.model_dump(), train=TrainConfig(ema_decay=0.999).model_dump()
        )
        assert module.ema_model is not None
        pairs = list(zip(module.model.parameters(), module.ema_model.parameters()))
        assert pairs
        for param, ema in pairs:
            # frozen weights are the same tensor; trained weights are a copy
            assert (param is ema) == (not param.requires_grad)
            assert not ema.requires_grad or param is ema
        assert any(p is e for p, e in pairs) and any(p is not e for p, e in pairs)
        # every tensor is counted once: the backbone is not in memory twice
        unique = {id(p) for p in module.parameters()}
        trained = sum(p.requires_grad for p in module.model.parameters())
        assert len(unique) == len(pairs) + trained

    def test_by_default_the_best_checkpoint_follows_the_ema(self, tmp_path):
        dataset = ToyDataset((4, 32, 32), "index")
        module = _fit(tmp_path, dataset, ToyDataset((4, 32, 32), "index", seed=1))
        assert module.ema_model is not None
        assert module.trainer.checkpoint_callback.monitor == "val_ema/loss"

    def test_the_warm_up_keeps_a_short_run_near_the_trained_weights(self):
        # After n steps the share of the initial weights is the product of the
        # decays. Without a warm-up, 80 steps leave 92%.
        share = 1.0
        for n in range(1, 81):
            share *= min(0.999, (1 + n) / (10 + n))
        assert share < 1e-6
        assert 0.999**80 > 0.92


class TestDeepSupervision:
    def _outputs(self):
        g = torch.Generator().manual_seed(0)
        return {
            "seg": torch.randn(2, 3, 16, 16, generator=g),
            "seg_ds1": torch.randn(2, 3, 8, 8, generator=g),
            "seg_ds2": torch.randn(2, 3, 4, 4, generator=g),
        }

    def test_weights_halve_per_level_and_sum_to_one(self):
        outputs = self._outputs()
        target = torch.randint(0, 3, (2, 16, 16))
        parts = [
            segmentation_loss(outputs["seg"], target),
            segmentation_loss(outputs["seg_ds1"], target[:, ::2, ::2]),
            segmentation_loss(outputs["seg_ds2"], target[:, ::4, ::4]),
        ]
        expected = (4 * parts[0] + 2 * parts[1] + parts[2]) / 7
        assert torch.allclose(deep_supervision_loss(outputs, "seg", target), expected)

    def test_without_coarse_outputs_it_is_the_segmentation_loss(self):
        outputs = {"seg": self._outputs()["seg"]}
        target = torch.randint(0, 3, (2, 16, 16))
        assert torch.equal(
            deep_supervision_loss(outputs, "seg", target),
            segmentation_loss(outputs["seg"], target),
        )

    def test_the_model_trains_with_the_coarse_outputs(self):
        cfg = default_config(
            channels=3, spatial_dims=2, task="seg", num_classes=3, backbone="dino_small"
        )
        module = McDINOModule(model=cfg.model_dump()).train()
        out = module(torch.randn(2, 3, 32, 32))
        assert {"mask_segmentation", "mask_segmentation_ds3"} <= set(out)
        loss = module.compute_loss(out, torch.randint(0, 3, (2, 32, 32)))
        loss.backward()
        head = module.model.tasks["seg"]
        assert head.decoder.ds_classifiers[0].weight.grad is not None
        assert head.tap_norms[0].weight.grad is not None
        assert set(module.eval()(torch.randn(2, 3, 32, 32))) == {"mask_segmentation"}

    def test_tap_norms_start_from_the_final_norm_of_the_backbone(self):
        import conftest

        def build(name, in_channels=3):
            backbone = conftest._fake_build_dino_backbone(name, in_channels)
            torch.nn.init.normal_(backbone.norm.weight)  # as if pretrained
            return backbone

        cfg = default_config(
            channels=4, spatial_dims=2, task="seg", num_classes=3, backbone="dino_small"
        )
        with patch("mcdino.backbone.build_dino_backbone", build):
            model = McDINOModule(model=cfg.model_dump()).model
        norm = model.encoder._dino.norm
        for tap_norm in model.tasks["seg"].tap_norms:
            assert torch.equal(tap_norm.weight, norm.weight)
            assert tap_norm.weight is not norm.weight
            assert tap_norm.weight.requires_grad and not norm.weight.requires_grad

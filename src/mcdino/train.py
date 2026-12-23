"""A minimal training loop for mcDINO, on Lightning.

Usage::

    config = config_from_sample(*train_set[0], num_classes=5)
    module = fit(config, train_set, val_set)
    metrics = evaluate(module, test_set)      # {"test/loss": ..., "test/cls/accuracy": ...}
    logits = predict(module, test_set)["logits"]

A checkpoint is loaded with ``McDINOModule.load_from_checkpoint(path)``.

Dataset contract. A ``torch.utils.data.Dataset`` whose items are
``(image, target)``:

- ``image``: float tensor ``(C, H, W)`` or ``(C, D, H, W)``; ``H`` and ``W``
  are multiples of the patch size (16).
- ``target``, classification: a class index, or a float multi-label vector
  ``(num_classes,)``.
- ``target``, segmentation: an integer mask with the spatial shape of the
  image; a leading channel axis of size 1 is accepted.
- A model with several tasks takes a dict of targets, keyed by task name.
- For a classification head with ``num_regions``: the item is
  ``({"image": image, "region_mask": mask}, target)``, with an integer mask of
  the spatial shape of the image (0 = no region) and one target per region,
  ``(num_regions,)``.

Metrics on the validation and test data, logged as ``{stage}/{task}/{name}``:

- classification with class indices: ``accuracy``, ``auroc`` and ``f1``
  (the last two are macro averages over the classes).
- multi-label classification: ``ap`` and ``auroc`` (macro averages).
- segmentation: ``dice`` (mean over the foreground classes per sample, then
  over the samples) and ``miou`` (over all classes, on the full dataset).

The module keeps an exponential moving average (EMA) of the trained weights
(``TrainConfig.ema_decay``). Validation and testing evaluate both: the trained
weights log ``{stage}/...``, the EMA weights ``{stage}_ema/...`` (e.g.
``val_ema/cls/accuracy``). ``best.ckpt`` and ``predict`` use the EMA weights.

To change the loop, subclass :class:`McDINOModule` (e.g. override
``compute_loss`` or ``build_metrics``) and pass Lightning callbacks to
:func:`fit`.
"""

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassF1Score,
    MulticlassJaccardIndex,
    MultilabelAUROC,
    MultilabelAveragePrecision,
)
from torchmetrics.segmentation import DiceScore

from mcdino.config import HeadConfig, McDINOConfig, TrainConfig
from mcdino.losses import classification_loss, deep_supervision_loss
from mcdino.model import McDINO
from mcdino.optim import OptimizerConfig, build_optimizer

Targets = torch.Tensor | Mapping[str, torch.Tensor]


def zscore_per_channel(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Z-score each channel of each sample over its spatial axes.

    ``x``: ``(B, C, H, W)`` or ``(B, C, D, H, W)``.
    """
    dims = tuple(range(2, x.ndim))
    x = x.float()
    return (x - x.mean(dim=dims, keepdim=True)) / (x.std(dim=dims, keepdim=True) + eps)


def _per_region(
    logits: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Logits per region ``(B, R, K)`` and their targets as ``B * R`` samples."""
    if logits.ndim == 3:
        return logits.flatten(0, 1), target.flatten(0, 1)
    return logits, target


def warmup_cosine(step: int, total: int, warmup: int, min_ratio: float) -> float:
    """Learning-rate factor at ``step``: linear warm-up, then cosine decay."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return min_ratio + (1 - min_ratio) * cosine


class McDINOModule(L.LightningModule):
    """mcDINO with its loss, optimizer and schedule.

    Args:
        model: a dumped :class:`McDINOConfig` (``config.model_dump()``).
        optimizer: a dumped :class:`OptimizerConfig`; default: the paper recipe.
        train: a dumped :class:`TrainConfig`; default: its defaults.

    The arguments are plain dicts so that a checkpoint can rebuild the module:
    ``McDINOModule.load_from_checkpoint(path)``.
    """

    # Checkpoints hold the trained tensors only; the frozen DINOv3 weights
    # come from the backbone source again at load time.
    strict_loading = False

    def __init__(
        self,
        model: dict[str, Any],
        optimizer: dict[str, Any] | None = None,
        train: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model_config = McDINOConfig.model_validate(model)
        self.optimizer_config = OptimizerConfig.model_validate(optimizer or {})
        self.train_config = TrainConfig.model_validate(train or {})
        self.model = McDINO(self.model_config)
        # The EMA of the trained weights of ``model``; starts at its initial
        # weights. The frozen weights are shared with ``model``, not copied.
        self.ema_model: McDINO | None = None
        if self.train_config.ema_decay is not None:
            frozen = {id(p): p for p in self.model.parameters() if not p.requires_grad}
            self.ema_model = copy.deepcopy(self.model, memo=frozen)
            self.ema_model.requires_grad_(False)
        self.metrics = torch.nn.ModuleDict()

    def forward(
        self, x: torch.Tensor | Mapping[str, torch.Tensor], ema: bool = False
    ) -> dict[str, torch.Tensor]:
        """``x``: a batch of images, or a dict with ``"image"`` and
        ``"region_mask"``. ``ema``: use the EMA weights."""
        if isinstance(x, Mapping):
            image, region_mask = x["image"], x.get("region_mask")
        else:
            image, region_mask = x, None
        if self.train_config.zscore:
            image = zscore_per_channel(image)
        if ema and self.ema_model is None:
            raise ValueError("No EMA weights: TrainConfig.ema_decay is not set.")
        model = self.ema_model if ema and self.ema_model is not None else self.model
        return model(image, region_mask=region_mask)

    # ------------------------------------------------------------------ loss

    def compute_loss(
        self, outputs: dict[str, torch.Tensor], targets: Targets
    ) -> torch.Tensor:
        """Sum of the task losses. Override to change the losses."""
        tasks = self.model_config.tasks
        if not isinstance(targets, Mapping):
            if len(tasks) != 1:
                raise ValueError(
                    f"the model has the tasks {list(tasks)}; pass a dict of "
                    "targets keyed by task name."
                )
            targets = {next(iter(tasks)): targets}
        total = torch.zeros((), device=self.device)
        for name, head in tasks.items():
            (key,) = head.output_keys()
            logits = outputs[key].float()
            if head.kind == "cls":
                total = total + classification_loss(*_per_region(logits, targets[name]))
            else:
                total = total + deep_supervision_loss(outputs, key, targets[name])
        return total

    def build_metrics(self, head: HeadConfig, target: torch.Tensor) -> MetricCollection:
        """The metrics of one task. A float target is a multi-label target.
        Override to change the metrics. They get class probabilities for
        classification and class indices for segmentation."""
        if head.kind != "cls":
            n = head.num_classes
            return MetricCollection(
                {
                    # ``average`` is explicit: its default is not the same in
                    # all torchmetrics versions.
                    "dice": DiceScore(
                        n,
                        include_background=False,
                        average="macro",
                        input_format="index",
                    ),
                    "miou": MulticlassJaccardIndex(n),
                }
            )
        n = head.num_classes
        if target.is_floating_point():
            return MetricCollection(
                {"ap": MultilabelAveragePrecision(n), "auroc": MultilabelAUROC(n)}
            )
        return MetricCollection(
            {
                "accuracy": MulticlassAccuracy(n, average="micro"),
                "auroc": MulticlassAUROC(n),
                "f1": MulticlassF1Score(n),
            }
        )

    def _update_metrics(
        self, outputs: dict[str, torch.Tensor], targets: Targets, stage: str
    ) -> None:
        tasks = self.model_config.tasks
        if not isinstance(targets, Mapping):
            targets = {next(iter(tasks)): targets}
        for name, head in tasks.items():
            (key,) = head.output_keys()
            logits, target = outputs[key].float(), targets[name]
            slot = f"{stage}/{name}"
            if slot not in self.metrics:  # the first batch tells the target type
                self.metrics[slot] = self.build_metrics(head, target).to(self.device)
            if head.kind == "cls":
                logits, target = _per_region(logits, target)
                # Probabilities, not logits: torchmetrics normalizes a batch
                # only if it has values outside [0, 1].
                multilabel = target.is_floating_point()
                logits = logits.sigmoid() if multilabel else logits.softmax(dim=-1)
            else:
                if target.ndim == logits.ndim:
                    target = target.squeeze(1)
                logits = logits.argmax(dim=1)
            cast(MetricCollection, self.metrics[slot]).update(logits, target.long())

    def _log_metrics(self, stage: str) -> None:
        for name in self.model_config.tasks:
            slot = f"{stage}/{name}"
            if slot in self.metrics:
                metrics = cast(MetricCollection, self.metrics[slot])
                values = {
                    f"{stage}/{name}/{k}": v for k, v in metrics.compute().items()
                }
                self.log_dict(values, sync_dist=True)
                metrics.reset()

    def _step(self, batch: Any, stage: str, ema: bool = False) -> torch.Tensor:
        x, targets = batch
        outputs = self(x, ema=ema)
        stage = f"{stage}_ema" if ema else stage
        batch_size = len(x["image"] if isinstance(x, Mapping) else x)
        loss = self.compute_loss(outputs, targets)
        if stage != "train":
            self._update_metrics(outputs, targets, stage)
        self.log(
            f"{stage}/loss",
            loss,
            prog_bar=True,
            batch_size=batch_size,
            sync_dist=stage != "train",
        )
        return loss

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        self._step(batch, "val")
        if self.ema_model is not None:
            self._step(batch, "val", ema=True)

    def test_step(self, batch: Any, batch_idx: int) -> None:
        self._step(batch, "test")
        if self.ema_model is not None:
            self._step(batch, "test", ema=True)

    def predict_step(self, batch: Any, batch_idx: int) -> dict[str, torch.Tensor]:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        return self(x, ema=self.ema_model is not None)

    def on_validation_epoch_end(self) -> None:
        for stage in ("val", "val_ema"):
            self._log_metrics(stage)

    def on_test_epoch_end(self) -> None:
        for stage in ("test", "test_ema"):
            self._log_metrics(stage)

    # ------------------------------------------------------------- optimizer

    def configure_optimizers(self) -> Any:
        optimizer = build_optimizer(self.model, self.optimizer_config)
        total = max(1, int(self.trainer.estimated_stepping_batches))
        warmup = min(self.train_config.warmup_steps, total // 2)
        min_ratio = self.train_config.min_lr_ratio
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: warmup_cosine(step, total, warmup, min_ratio)
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def optimizer_step(self, *args: Any, **kwargs: Any) -> None:
        super().optimizer_step(*args, **kwargs)
        # Once per optimizer step, not per micro-batch of gradient accumulation.
        decay = self.train_config.ema_decay
        if self.ema_model is None or decay is None:
            return
        n = self.trainer.global_step + 1  # this optimizer step, from 1
        with torch.no_grad():
            weight = 1 - min(decay, (1 + n) / (10 + n))
            for param, ema in zip(
                self.model.parameters(), self.ema_model.parameters(), strict=True
            ):
                if param.requires_grad:
                    ema.lerp_(param, weight)

    # ----------------------------------------------------------- checkpoints

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        trained = [n for n, p in self.model.named_parameters() if p.requires_grad]
        kept = {f"{prefix}.{n}" for prefix in ("model", "ema_model") for n in trained}
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items() if key in kept
        }


def fit(
    config: McDINOConfig,
    train_dataset: Dataset[Any],
    val_dataset: Dataset[Any] | None = None,
    *,
    train_config: TrainConfig | None = None,
    optimizer_config: OptimizerConfig | None = None,
    callbacks: Sequence[Callback] = (),
    **trainer_kwargs: Any,
) -> McDINOModule:
    """Train mcDINO on a dataset and return the trained module.

    With a validation set, the returned module has the weights of the best
    checkpoint (``best.ckpt``); without one, those of the last step.

    Args:
        config: the model config, e.g. from ``config_from_sample``.
        train_dataset / val_dataset: see the dataset contract in the module
            docstring. Without a validation set, the last checkpoint is kept;
            with one, also the best by ``train_config.monitor`` (default: the
            validation loss of the EMA weights).
        train_config / optimizer_config: loop and optimizer settings;
            default: the recipe.
        callbacks: additional Lightning callbacks.
        **trainer_kwargs: passed to ``lightning.Trainer`` (they win over the
            values derived from ``train_config``).

    Checkpoints are written to ``train_config.out_dir`` (``last.ckpt``, ``best.ckpt``).
    """
    train = train_config or TrainConfig()
    optimizer = optimizer_config or OptimizerConfig()
    L.seed_everything(train.seed, workers=True)
    module = McDINOModule(
        model=config.model_dump(),
        optimizer=optimizer.model_dump(),
        train=train.model_dump(),
    )

    stage = "val" if train.ema_decay is None else "val_ema"
    monitor = train.monitor or f"{stage}/loss"
    # ``last.ckpt`` after every epoch. ``save_last`` of the other callback is
    # not used: it writes only when ``best.ckpt`` changes.
    checkpoints = [
        ModelCheckpoint(
            dirpath=train.out_dir, filename="last", enable_version_counter=False
        )
    ]
    if val_dataset is not None:
        best = ModelCheckpoint(
            dirpath=train.out_dir,
            filename="best",
            monitor=monitor,
            mode=train.monitor_mode,
            save_top_k=1,
            enable_version_counter=False,
        )
        checkpoints.insert(0, best)  # ``trainer.checkpoint_callback``
    kwargs: dict[str, Any] = {
        "default_root_dir": train.out_dir,
        "max_epochs": train.epochs,
        "precision": train.precision,
        "gradient_clip_val": train.grad_clip,
        "callbacks": [*checkpoints, *callbacks],
    }
    kwargs.update(trainer_kwargs)
    trainer = L.Trainer(**kwargs)
    trainer.fit(
        module,
        _loader(train_dataset, train, shuffle=True),
        _loader(val_dataset, train, shuffle=False) if val_dataset is not None else None,
    )
    if val_dataset is not None and best.best_model_path:
        state = torch.load(best.best_model_path, map_location="cpu", weights_only=True)
        module.load_state_dict(state["state_dict"], strict=False)
    return module


def evaluate(
    module: McDINOModule, dataset: Dataset[Any], **trainer_kwargs: Any
) -> dict[str, float]:
    """Loss and metrics of a trained module on a dataset, as
    ``{"test/loss": ..., "test/{task}/{name}": ...}`` for the trained weights
    and, with an EMA, the same under ``test_ema/`` for the EMA weights."""
    trainer = _inference_trainer(module, trainer_kwargs)
    loader = _loader(dataset, module.train_config, shuffle=False)
    return dict(trainer.test(module, loader, verbose=False)[0])


def predict(
    module: McDINOModule, dataset: Dataset[Any], **trainer_kwargs: Any
) -> dict[str, torch.Tensor]:
    """The model outputs (logits) for a dataset, by output key, on the CPU;
    of the EMA weights if the module has them.

    The items of the dataset are images or ``(image, target)`` pairs.
    """
    trainer = _inference_trainer(module, trainer_kwargs)
    loader = _loader(dataset, module.train_config, shuffle=False)
    batches = trainer.predict(module, loader) or []
    return {
        key: torch.cat([batch[key].float().cpu() for batch in batches])
        for key in batches[0]
    }


def _loader(dataset: Dataset[Any], cfg: TrainConfig, shuffle: bool) -> DataLoader[Any]:
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=cfg.num_workers,
        persistent_workers=cfg.num_workers > 0,
        pin_memory=True,
    )


def _inference_trainer(
    module: McDINOModule, trainer_kwargs: dict[str, Any]
) -> L.Trainer:
    kwargs: dict[str, Any] = {
        "precision": module.train_config.precision,
        "logger": False,
        "enable_checkpointing": False,
    }
    return L.Trainer(**(kwargs | trainer_kwargs))

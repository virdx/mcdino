# Adapted from nnU-Net v2 (Apache-2.0, Copyright 2019 DKFZ), with changes; see NOTICE.
"""Tumour Dice of MAMA-MIA cases on their native grid.

Each validation case is predicted on nnU-Net's preprocessed grid with sliding
windows of the training patch, half a patch apart and Gaussian weighted, without
test-time augmentation (nnU-Net's ``predict_sliding_window_return_logits``). The
logits are exported as nnU-Net exports them
(``convert_predicted_logits_to_segmentation_with_correct_shape``): resampled to
the native spacing with the plan's settings, argmaxed, and put back into the
uncropped volume, which is the grid of the raw dataset of :mod:`mamamia.prepare`.
The Dice of each case is computed against the labels of that dataset
(``gt_segmentations``).
"""

import csv
import itertools
import json
import logging
import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, Executor, ProcessPoolExecutor, wait
from pathlib import Path

import lightning as L
import numpy as np
import SimpleITK as sitk
import torch
from scipy.ndimage import gaussian_filter

from mamamia.volumes import fold_cases, load_case, plans
from mcdino.train import McDINOModule

logger = logging.getLogger(__name__)
WEIGHTS = ("main", "ema")
WORKERS = 8  # processes that resample and score while the GPU predicts


def gaussian_weights(patch: tuple[int, ...], sigma_scale: float = 1 / 8) -> np.ndarray:
    """nnU-Net's ``compute_gaussian``: peak 1, no zeros."""
    impulse = np.zeros(patch)
    impulse[tuple(p // 2 for p in patch)] = 1
    sigmas = [p * sigma_scale for p in patch]
    weights = gaussian_filter(impulse, sigmas, 0, mode="constant", cval=0)
    weights /= weights.max()
    weights[weights == 0] = weights[weights > 0].min()
    return weights.astype(np.float32)


def window_starts(size: int, patch: int, step: float = 0.5) -> list[int]:
    """nnU-Net's ``compute_steps_for_sliding_window`` along one axis."""
    n = int(np.ceil((size - patch) / (patch * step))) + 1
    if n == 1:
        return [0]
    return [int(np.round((size - patch) / (n - 1) * i)) for i in range(n)]


@torch.no_grad()
def window_logits(
    module: McDINOModule,
    image: np.ndarray,
    patch: tuple[int, ...],
    ema: bool,
    batch_size: int = 4,
) -> np.ndarray:
    """Logits (K, D, H, W) of one case ``image`` (C, D, H, W) on its grid:
    windows of ``patch`` with half a patch of overlap, Gaussian weighted."""
    device = module.device
    shape = image.shape[1:]
    pad = [max(p - s, 0) for p, s in zip(patch, shape)]
    padding = [(p // 2, p - p // 2) for p in pad]
    x = torch.from_numpy(np.pad(image, [(0, 0), *padding])).to(device)
    padded = x.shape[1:]
    weights = torch.from_numpy(gaussian_weights(patch)).to(device)
    starts = [window_starts(s, p) for s, p in zip(padded, patch)]
    windows = [
        tuple(slice(s, s + p) for s, p in zip(corner, patch))
        for corner in itertools.product(*starts)
    ]
    logits: torch.Tensor | None = None
    total = torch.zeros(padded, device=device)
    for i in range(0, len(windows), batch_size):
        chunk = windows[i : i + batch_size]
        batch = torch.stack([x[(slice(None), *w)] for w in chunk])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = module(batch, ema=ema)["mask_segmentation"].float()
        if logits is None:
            logits = torch.zeros((pred.shape[1], *padded), device=device)
        for w, p in zip(chunk, pred):
            logits[(slice(None), *w)] += p * weights
            total[w] += weights
    assert logits is not None
    crop = tuple(slice(lo, lo + s) for (lo, _), s in zip(padding, shape))
    return (logits / total)[(slice(None), *crop)].cpu().numpy()


def to_native(logits: np.ndarray, properties: dict, plan: dict) -> np.ndarray:
    """nnU-Net's export of logits (K, D, H, W) on the preprocessed grid: the
    label map on the case's native, uncropped grid."""
    from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
    from nnunetv2.preprocessing.resampling.default_resampling import (
        resample_data_or_seg_to_shape,
    )

    config = plan["configurations"]["3d_fullres"]
    if config["resampling_fn_probabilities"] != "resample_data_or_seg_to_shape":
        raise ValueError(
            f"unexpected resampling {config['resampling_fn_probabilities']}"
        )
    if list(plan["transpose_forward"]) != [0, 1, 2]:
        raise ValueError("a transposed plan is not supported")
    native = resample_data_or_seg_to_shape(
        torch.from_numpy(logits),
        properties["shape_after_cropping_and_before_resampling"],
        config["spacing"],
        properties["spacing"],
        **config["resampling_fn_probabilities_kwargs"],
    )
    labels = np.asarray(native).argmax(axis=0).astype(np.uint8)
    full = np.zeros(properties["shape_before_cropping"], dtype=np.uint8)
    return insert_crop_into_image(full, labels, properties["bbox_used_for_cropping"])


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice of two binary masks; 0 when both are empty."""
    pred, gt = pred > 0, gt > 0
    union = int(pred.sum()) + int(gt.sum())
    return 2.0 * int((pred & gt).sum()) / union if union else 0.0


def _score(args: tuple) -> dict:
    case, logits, properties, plan, gt_path = args
    pred = to_native(logits, properties, plan)
    gt = sitk.GetArrayFromImage(sitk.ReadImage(str(gt_path)))
    if pred.shape != gt.shape:
        raise ValueError(f"{case}: prediction {pred.shape} vs ground truth {gt.shape}")
    return {"case": case, "dice": dice(pred, gt)}


def evaluate_cases(
    module: McDINOModule,
    preprocessed: Path,
    cases: list[str],
    patch: tuple[int, ...],
    ema: bool,
    pool: Executor,
) -> list[dict]:
    """Native-grid Dice of each case, ``[{"case", "dice"}]``; the resampling
    and scoring run in ``pool`` while the GPU predicts the next case."""
    preprocessed = Path(preprocessed)
    plan = plans(preprocessed)
    was_training = module.training
    module.eval()
    jobs = []
    for case in cases:
        # bound the queued logits to two cases per worker
        while sum(not job.done() for job in jobs) >= 2 * WORKERS:
            wait([job for job in jobs if not job.done()], return_when=FIRST_COMPLETED)
        image, properties = load_case(preprocessed, case)
        logits = window_logits(module, image, patch, ema)
        gt_path = preprocessed / "gt_segmentations" / f"{case}.nii.gz"
        jobs.append(pool.submit(_score, (case, logits, properties, plan, gt_path)))
    rows = [job.result() for job in jobs]
    module.train(was_training)
    return rows


class MamaMiaEvaluation(L.Callback):
    """Scores the main and the EMA weights on the validation cases after the
    epochs in ``epochs`` (1-based). Each evaluation is a JSON line in
    ``{out_dir}/val_metrics.jsonl`` (mean Dice per weights) and a per-case CSV in
    ``{out_dir}/cases/``."""

    def __init__(
        self,
        preprocessed: Path,
        fold: int,
        out_dir: Path,
        patch: tuple[int, ...],
        epochs: set[int],
    ) -> None:
        self.preprocessed = Path(preprocessed)
        self.cases = fold_cases(self.preprocessed, fold, "val")
        self.out_dir = Path(out_dir)
        self.patch = tuple(patch)
        self.epochs = set(epochs)

    def history(self) -> list[dict]:
        path = self.out_dir / "val_metrics.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]

    def on_train_epoch_end(self, trainer: L.Trainer, module: McDINOModule) -> None:
        epoch = trainer.current_epoch + 1
        if epoch not in self.epochs:
            return
        t0 = time.time()
        row: dict = {"epoch": epoch, "step": trainer.global_step}
        folder = self.out_dir / "cases"
        folder.mkdir(parents=True, exist_ok=True)
        # spawned, not forked, so that the workers have no CUDA context
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(WORKERS, mp_context=context) as pool:
            for weights in WEIGHTS:
                rows = evaluate_cases(
                    module,
                    self.preprocessed,
                    self.cases,
                    self.patch,
                    weights == "ema",
                    pool,
                )
                row[weights] = float(np.mean([r["dice"] for r in rows]))
                csv_path = folder / f"{weights}_ep{epoch:04d}.csv"
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["case", "dice"])
                    writer.writeheader()
                    writer.writerows(rows)
        row["seconds"] = round(time.time() - t0)
        logger.info("epoch %d: %s", epoch, json.dumps(row))
        with open(self.out_dir / "val_metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

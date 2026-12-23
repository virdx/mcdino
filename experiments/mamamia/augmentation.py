# Adapted from nnU-Net v2 (Apache-2.0, Copyright 2019 DKFZ), with changes; see NOTICE.
"""The data augmentation of nnU-Net (v2) for MAMA-MIA patches.

The plan's patch (56 x 192 x 192 at 2 x 0.70 x 0.70 mm) is anisotropic
(192 / 56 > 3, nnU-Net's ``ANISO_THRESHOLD``), so nnU-Net augments it with
dummy-2D augmentation: rotation of up to 180 degrees and scaling in the plane
of each slice, and low-resolution simulation that leaves the slice axis alone.
The transforms and their settings are those of
``nnUNetTrainer.get_training_transforms`` for that case, without a mask
(``use_mask_for_norm`` is False for the DCE phases), kept verbatim so that they
can be checked against nnU-Net; :func:`initial_window` is its
``configure_rotation_dummyDA_mirroring_and_inital_patch_size``.
"""

import numpy as np
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.intensity.brightness import (
    MultiplicativeBrightnessTransform,
)
from batchgeneratorsv2.transforms.intensity.contrast import (
    BGContrast,
    ContrastTransform,
)
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import (
    GaussianNoiseTransform,
)
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import (
    SimulateLowResolutionTransform,
)
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.pseudo2d import (
    Convert2DTo3DTransform,
    Convert3DTo2DTransform,
)
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTransform

ROTATION = (-np.pi, np.pi)  # dummy-2D: 180 degrees in the plane of the slices


def initial_window(patch: tuple[int, ...]) -> tuple[int, ...]:
    """The window nnU-Net reads before augmentation (``get_patch_size`` with
    the rotation capped at 90 degrees about each axis and a zoom-out to 0.85),
    with the patch's own depth, as nnU-Net sets it for dummy-2D augmentation."""
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    rotations = [
        np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    ]
    coords = np.array(patch, dtype=float)
    size = coords.copy()
    for rotation in rotations:
        size = np.maximum(size, np.abs(rotation @ coords))
    window = [int(v) for v in size / 0.85]
    return (int(patch[0]), *window[1:])


def nnunet_transforms(patch: tuple[int, ...]) -> BasicTransform:
    """Augmentation of a window ``(C, *initial_window(patch))`` with its
    segmentation (-1 outside the volume): rotation and scaling of each slice,
    then noise, blur, brightness, contrast, low resolution within the slices,
    gamma and mirroring; -1 becomes background. Call it as
    ``transforms(image=image, segmentation=seg)``; the output is cropped to
    ``patch`` around the centre.
    """
    return ComposeTransforms(
        [
            Convert3DTo2DTransform(),
            SpatialTransform(
                tuple(patch[1:]),
                patch_center_dist_from_border=0,
                random_crop=False,
                p_elastic_deform=0,
                p_rotation=0.2,
                rotation=ROTATION,
                p_scaling=0.2,
                scaling=(0.7, 1.4),
                p_synchronize_scaling_across_axes=1,
                bg_style_seg_sampling=False,
                border_mode_seg="constant",
                padding_value_seg=-1,
            ),
            Convert2DTo3DTransform(),
            RandomTransform(
                GaussianNoiseTransform(
                    noise_variance=(0, 0.1), p_per_channel=1, synchronize_channels=True
                ),
                apply_probability=0.1,
            ),
            RandomTransform(
                GaussianBlurTransform(
                    blur_sigma=(0.5, 1.0),
                    synchronize_channels=False,
                    synchronize_axes=False,
                    p_per_channel=0.5,
                    benchmark=True,
                ),
                apply_probability=0.2,
            ),
            RandomTransform(
                MultiplicativeBrightnessTransform(
                    multiplier_range=BGContrast((0.75, 1.25)),
                    synchronize_channels=False,
                    p_per_channel=1,
                ),
                apply_probability=0.15,
            ),
            RandomTransform(
                ContrastTransform(
                    contrast_range=BGContrast((0.75, 1.25)),
                    preserve_range=True,
                    synchronize_channels=False,
                    p_per_channel=1,
                ),
                apply_probability=0.15,
            ),
            RandomTransform(
                SimulateLowResolutionTransform(
                    scale=(0.5, 1),
                    synchronize_channels=False,
                    synchronize_axes=True,
                    ignore_axes=(0,),
                    allowed_channels=None,
                    p_per_channel=0.5,
                ),
                apply_probability=0.25,
            ),
            RandomTransform(
                GammaTransform(
                    gamma=BGContrast((0.7, 1.5)),
                    p_invert_image=1,
                    synchronize_channels=False,
                    p_per_channel=1,
                    p_retain_stats=1,
                ),
                apply_probability=0.1,
            ),
            RandomTransform(
                GammaTransform(
                    gamma=BGContrast((0.7, 1.5)),
                    p_invert_image=0,
                    synchronize_channels=False,
                    p_per_channel=1,
                    p_retain_stats=1,
                ),
                apply_probability=0.3,
            ),
            MirrorTransform(allowed_axes=(0, 1, 2)),
            RemoveLabelTransform(-1, 0),
        ]
    )

"""Albumentations transform pipelines for uniform classification."""

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

from tatneft_uniform_detector.constants import ClassificationConstants
from tatneft_uniform_detector.data.constants import TransformConstants


def build_train_transform(
    image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
    grayscale_prob: float = TransformConstants.DEFAULT_GRAYSCALE_PROB.value,
    seed: int | None = None,
) -> A.Compose:
    """Build the training augmentation pipeline matching the research notebook."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.OneOf(
                [
                    A.Perspective(
                        scale=(0.03, 0.05),
                        keep_size=False,
                        fit_output=False,
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=TransformConstants.BORDER_FILL_RGB.value,
                        p=1.0,
                    ),
                    A.OpticalDistortion(
                        distort_limit=(-0.03, 0.03),
                        mode="camera",
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=TransformConstants.BORDER_FILL_RGB.value,
                        p=1.0,
                    ),
                ],
                p=0.5,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=0.05,
                        contrast_limit=0.1,
                    ),
                    A.ColorJitter(
                        brightness=0.05,
                        contrast=0.1,
                        saturation=0.1,
                        hue=0.05,
                    ),
                    A.CLAHE(clip_limit=(1, 4), tile_grid_size=(8, 8), p=1.0),
                ],
                p=0.75,
            ),
            A.OneOf(
                [
                    A.Spatter(
                        mean=(0.55, 0.68),
                        std=(0.20, 0.30),
                        gauss_sigma=(1.5, 2.5),
                        cutout_threshold=(0.65, 0.75),
                        intensity=(0.25, 0.50),
                        mode="rain",
                        p=1.0,
                    ),
                    A.RandomSunFlare(
                        flare_roi=(0.0, 0.0, 1.0, 1.0),
                        src_radius=40,
                        num_flare_circles_range=(2, 5),
                        method="overlay",
                        p=1.0,
                    ),
                ],
                p=0.3,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.GaussNoise(std_range=(0.01, 0.05), p=1.0),
                    A.ImageCompression(quality_range=(50, 90), p=1.0),
                ],
                p=0.7,
            ),
            A.Affine(
                scale=(0.75, 1.25),
                translate_percent={
                    "x": (-0.12, 0.12),
                    "y": (-0.12, 0.12),
                },
                rotate=(-18, 18),
                shear={
                    "x": (-10, 10),
                    "y": (-6, 6),
                },
                keep_ratio=True,
                balanced_scale=True,
                border_mode=cv2.BORDER_CONSTANT,
                fill=TransformConstants.BORDER_FILL_RGB.value,
                p=0.85,
            ),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(0.05, 0.18),
                hole_width_range=(0.05, 0.18),
                fill="random_uniform",
                p=0.4,
            ),
            A.ToGray(num_output_channels=3, p=grayscale_prob),
            A.Resize(image_size, image_size),
            A.Normalize(),
            ToTensorV2(),
        ],
        seed=seed,
    )


def build_grayscale_val_transform(
    image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
    seed: int | None = None,
) -> A.Compose:
    """Build the grayscale validation transform pipeline."""
    return A.Compose(
        [
            A.ToGray(num_output_channels=3, p=1.0),
            A.Resize(image_size, image_size),
            A.Normalize(),
            ToTensorV2(),
        ],
        seed=seed,
    )


def build_color_val_transform(
    image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
    seed: int | None = None,
) -> A.Compose:
    """Build the color validation transform pipeline."""
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(),
            ToTensorV2(),
        ],
        seed=seed,
    )

"""Dataset and LightningDataModule for Tatneft uniform classification."""

import csv
import random
from pathlib import Path

import albumentations as A
import lightning.pytorch as pl
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from tatneft_uniform_detector.constants import ClassificationConstants
from tatneft_uniform_detector.data.constants import (
    DataConstants,
    DownloadConstants,
    TransformConstants,
)
from tatneft_uniform_detector.data.download import ensure_data
from tatneft_uniform_detector.data.transforms import (
    build_color_val_transform,
    build_grayscale_val_transform,
    build_train_transform,
)


def seed_worker(worker_id: int) -> None:
    """Seed Python, NumPy, and Albumentations RNGs inside a DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    transform = getattr(worker_info.dataset, "transform", None)
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(worker_seed)


class UniformCropDataset(Dataset):
    """Binary crop dataset returning ``(image_tensor, label_tensor)`` pairs."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform: A.Compose | None = None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor | np.ndarray, torch.Tensor]:
        image_path, label = self.samples[index]
        with Image.open(image_path) as image_file:
            image = np.asarray(image_file.convert("RGB"))

        if self.transform is not None:
            image = self.transform(image=image)["image"]

        label_tensor = torch.tensor(label, dtype=torch.float32)
        return image, label_tensor


def _load_samples_from_metadata(
    data_dir: Path,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Load train and validation sample lists from ``metadata.csv``."""
    metadata_path = data_dir / DataConstants.METADATA_FILENAME.value
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    with metadata_path.open("r", newline="", encoding="utf-8") as metadata_file:
        reader = csv.DictReader(metadata_file)
        for row in reader:
            sample = (data_dir / row["file_path"], int(row["label"]))
            split = row["split"].strip().lower()
            if split == "train":
                train_samples.append(sample)
            elif split == "val":
                val_samples.append(sample)

    return train_samples, val_samples


def _load_samples_from_folders(
    data_dir: Path,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Fallback loader scanning ``{train,val}/{no_uniform,in_uniform}``."""
    splits: dict[str, list[tuple[Path, int]]] = {"train": [], "val": []}

    for split_name, samples in splits.items():
        for class_name, label in ClassificationConstants.CLASS_TO_LABEL.value.items():
            class_dir = data_dir / split_name / class_name
            if not class_dir.is_dir():
                continue
            for file_path in sorted(class_dir.iterdir()):
                if (
                    file_path.is_file()
                    and file_path.suffix.lower() in DataConstants.IMAGE_EXTENSIONS.value
                ):
                    samples.append((file_path, label))

    return splits["train"], splits["val"]


class UniformDataModule(pl.LightningDataModule):
    """LightningDataModule for binary Tatneft uniform classification.

    Produces a training loader with strong Albumentations augmentations and two
    validation loaders: ``[grayscale_val_loader, color_val_loader]``.
    """

    def __init__(
        self,
        data_dir: str | Path = Path("data"),
        batch_size: int = DataConstants.DEFAULT_BATCH_SIZE.value,
        image_size: int = ClassificationConstants.DEFAULT_IMAGE_SIZE.value,
        num_workers: int = DataConstants.DEFAULT_NUM_WORKERS.value,
        seed: int = DataConstants.DEFAULT_SEED.value,
        grayscale_prob: float = TransformConstants.DEFAULT_GRAYSCALE_PROB.value,
        repo_id: str = DownloadConstants.DEFAULT_REPO_ID.value,
        revision: str | None = DownloadConstants.DEFAULT_REVISION.value,
        use_dvc: bool = True,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.image_size = image_size
        self.num_workers = num_workers
        self.seed = seed
        self.grayscale_prob = grayscale_prob
        self.repo_id = repo_id
        self.revision = revision
        self.use_dvc = use_dvc

        self.pos_weight = 1.0
        self.num_train_samples = 0
        self.num_val_samples = 0
        self.train_dataset: UniformCropDataset | None = None
        self.grayscale_val_dataset: UniformCropDataset | None = None
        self.color_val_dataset: UniformCropDataset | None = None

    def prepare_data(self) -> None:
        """Download the dataset via DVC or Hugging Face if missing."""
        ensure_data(
            data_dir=self.data_dir,
            repo_id=self.repo_id,
            revision=self.revision,
            use_dvc=self.use_dvc,
        )

    def setup(self, stage: str | None = None) -> None:
        """Load sample lists, compute class weights, and build datasets."""
        del stage
        if (
            self.train_dataset is not None
            and self.grayscale_val_dataset is not None
            and self.color_val_dataset is not None
        ):
            return

        if (self.data_dir / DataConstants.METADATA_FILENAME.value).is_file():
            train_samples, val_samples = _load_samples_from_metadata(self.data_dir)
        else:
            train_samples, val_samples = _load_samples_from_folders(self.data_dir)

        if not train_samples:
            raise ValueError(f"No training samples found in {self.data_dir}.")
        if not val_samples:
            raise ValueError(f"No validation samples found in {self.data_dir}.")

        num_positive = sum(1 for _, label in train_samples if label == 1)
        num_negative = sum(1 for _, label in train_samples if label == 0)
        if num_positive == 0:
            raise ValueError("Training split contains zero positive samples.")

        self.pos_weight = num_negative / num_positive
        self.num_train_samples = len(train_samples)
        self.num_val_samples = len(val_samples)

        train_transform = build_train_transform(
            image_size=self.image_size,
            grayscale_prob=self.grayscale_prob,
            seed=self.seed,
        )
        grayscale_val_transform = build_grayscale_val_transform(
            image_size=self.image_size,
            seed=self.seed,
        )
        color_val_transform = build_color_val_transform(
            image_size=self.image_size,
            seed=self.seed,
        )

        self.train_dataset = UniformCropDataset(
            samples=train_samples,
            transform=train_transform,
        )
        self.grayscale_val_dataset = UniformCropDataset(
            samples=val_samples,
            transform=grayscale_val_transform,
        )
        self.color_val_dataset = UniformCropDataset(
            samples=val_samples,
            transform=color_val_transform,
        )

    def _build_loader(
        self,
        dataset: UniformCropDataset,
        shuffle: bool,
        seed_offset: int,
    ) -> DataLoader:
        """Create a seeded DataLoader for train or validation datasets."""
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(self.seed + seed_offset),
        )

    def train_dataloader(self) -> DataLoader:
        """Return the shuffled training DataLoader."""
        if self.train_dataset is None:
            raise RuntimeError("Call setup() before train_dataloader().")
        return self._build_loader(
            self.train_dataset,
            shuffle=True,
            seed_offset=0,
        )

    def val_dataloader(self) -> list[DataLoader]:
        """Return ``[grayscale_val_loader, color_val_loader]``."""
        if self.grayscale_val_dataset is None or self.color_val_dataset is None:
            raise RuntimeError("Call setup() before val_dataloader().")
        grayscale_loader = self._build_loader(
            self.grayscale_val_dataset,
            shuffle=False,
            seed_offset=1,
        )
        color_loader = self._build_loader(
            self.color_val_dataset,
            shuffle=False,
            seed_offset=2,
        )
        return [grayscale_loader, color_loader]

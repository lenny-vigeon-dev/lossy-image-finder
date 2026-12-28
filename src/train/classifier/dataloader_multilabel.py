import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from src.config.schema import ConfigGeneral
from src.dataloaders import COMPRESSIONS, COMPRESSORS
from src.train.classifier.dataloader import (
    random_crop_box,
    region_around,
    list_images,
    MIN_QUALITY,
    MAX_QUALITY,
    RESAMPLINGS
)

from src.models.classifiers import AClassifierModel
from src.train.classifier.crops_cache import CachedTrainLoader, cached_train_loader



def pick_compressions(available: list[str], rng: random.Random) -> list[str]:
    """The compressions to apply, in order. Example: "jpeg" -> ["jpeg"], "clean" -> [], "mix" -> ["av1", "jpeg"]"""
    total: int = len(available) + 2 # For mix and clean
    label: int = rng.randrange(total)
    if label == total - 2:
        return []
    if label == total - 1:
        return rng.sample(available, rng.randint(2, len(available)))
    return [available[label]]



class CompressionDatasetMultiLabel(Dataset):
    """Returns (image, label): a randomly compressed crop in [-1, 1], and the index of its class in classes."""

    def __init__(
        self,
        files: list[Path],
        classes: list[str],
        input_resolution: tuple[int, int],
        seed: int | None = None
    ) -> None:
        self.files: list[Path] = files
        self.classes: list[str] = classes
        self.compressions: list[str] = [name for name in classes if name in COMPRESSIONS]
        self.input_resolution: tuple[int, int] = input_resolution
        self.seed: int | None = seed  # when set, an image gets the same treatment at every epoch

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[Tensor, int | Tensor]:
        rng = random.Random() if self.seed is None else random.Random(f"{self.seed}-{index}")

        compressions = pick_compressions(self.compressions, rng)
        # A clean image borrows the limit of a random compression, so that a dezoom does not give the class away
        max_dezoom = 4

        with Image.open(self.files[index]) as source:
            box = random_crop_box(source.size, self.input_resolution, max_dezoom, rng)
            region = region_around(box, source.size)
            if isinstance(source.info.get("transparency"), bytes):
                source = source.convert("RGBA")  # palette image: Pillow warns when it goes straight to RGB
            image = source.convert("RGB").crop(region)

        for name in compressions:
            image = COMPRESSORS[name](image, rng.randint(MIN_QUALITY, MAX_QUALITY))

        left, top, right, bottom = box
        image = image.crop((left - region[0], top - region[1], right - region[0], bottom - region[1]))
        input_height, input_width = self.input_resolution
        image = image.resize((input_width, input_height), rng.choice(RESAMPLINGS))  # does nothing at 1x
        return (
            TF.to_tensor(image) * 2 - 1,
            torch.tensor([int(c in compressions) for c in self.classes], dtype=torch.float32)
        )


def load_dataloaders_multilabel(
    general: ConfigGeneral,
    train_workers: int,
    model: AClassifierModel,
    device: torch.device
) -> tuple[DataLoader | CachedTrainLoader, DataLoader]:
    """Split the images of the dataset folder into train/validation, and return both loaders."""
    files = list_images(general.dataset_path)
    if len(files) < 2:
        raise ValueError(f"Need at least two PNG or BMP images in {general.dataset_path} for training and validation")

    random.Random(general.split_seed).shuffle(files)
    validation_size = max(1, int(len(files) * general.validation_ratio))

    train_dataset = CompressionDatasetMultiLabel(
        files[validation_size:],
        model.classes,
        model.input_resolution
    )
    validation_dataset = CompressionDatasetMultiLabel(
        files[:validation_size],
        model.classes,
        model.input_resolution,
        seed=general.split_seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=general.batch_size,
        shuffle=True,
        num_workers=train_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=train_workers > 0,
        in_order=False
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=general.batch_size,
        shuffle=False,
        num_workers=general.validation_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,  # read only once, before the training: the workers then close and free their RAM
    )
    if general.crops_cache_dir is not None:
        train_loader = cached_train_loader(
            train_loader, train_dataset.files, model.classes, model.input_resolution, general.crops_cache_dir, device,
            extra_code=(Path(__file__),),
        )
    return train_loader, validation_loader

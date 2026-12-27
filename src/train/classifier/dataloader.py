import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from src.config.schema import ConfigGeneral
from src.dataloaders import COMPRESSIONS, COMPRESSORS, MAX_DEZOOMS
from src.models.classifiers import AClassifierModel
from src.train.classifier.crops_cache import CachedTrainLoader, cached_train_loader

# Lossless formats only: a JPEG or WebP source already has artifacts, and would be wrongly labeled "clean"
IMAGE_SUFFIXES: set[str] = {".png", ".bmp"}

MIN_QUALITY: int = 1
MAX_QUALITY: int = 100

ZOOM_CHANCE: float = 0.125
DEZOOM_CHANCE: float = 0.125  # the remaining 75% is an exact 1x crop
MAX_ZOOM: float = 4

# Largest coding block of the formats (AV1 superblock). Compressed regions start on a multiple of it
BLOCK_GRID: int = 128

RESAMPLINGS: list[Image.Resampling] = list(Image.Resampling)  # nearest, box, bilinear, hamming, bicubic, lanczos

Box = tuple[int, int, int, int]  # left, top, right, bottom


def list_images(folder: Path) -> list[Path]:
    """Every lossless image in the folder and its subfolders, sorted so that the split is reproducible."""
    return sorted(
        Path(directory, name)
        for directory, _, names in os.walk(folder)
        for name in names if os.path.splitext(name)[1].lower() in IMAGE_SUFFIXES
    )


def pick_compressions(label: str, available: list[str], rng: random.Random) -> list[str]:
    """The compressions to apply, in order. Example: "jpeg" -> ["jpeg"], "clean" -> [], "mix" -> ["av1", "jpeg"]"""
    if label == "clean":
        return []
    if label == "mix":
        return rng.sample(available, rng.randint(2, len(available)))
    return [label]


def random_scale(max_dezoom: float, rng: random.Random) -> float:
    """Image pixels per model pixel: 1 = untouched, 0.25 = zoomed 4x, 8 = dezoomed 8x."""
    draw = rng.random()
    # Exponents: 1x to 2x is as likely as 2x to 4x. A plain uniform draw would be nearly all extreme dezooms
    if draw < ZOOM_CHANCE:
        return MAX_ZOOM ** -rng.random()
    if draw < ZOOM_CHANCE + DEZOOM_CHANCE:
        return max_dezoom ** rng.random()
    return 1.0


def random_crop_box(
    image_size: tuple[int, int],
    input_resolution: tuple[int, int],
    max_dezoom: int,
    rng: random.Random,
) -> Box:
    """A random crop with the ratio of input_resolution (height, width). image_size is (width, height), as in Pillow."""
    image_width, image_height = image_size
    input_height, input_width = input_resolution

    largest_scale = min(image_width / input_width, image_height / input_height)  # below 1 for tiny images
    scale = min(random_scale(max(1.0, min(max_dezoom, largest_scale)), rng), largest_scale)

    crop_width = max(1, round(input_width * scale))
    crop_height = max(1, round(input_height * scale))
    left = rng.randint(0, image_width - crop_width)
    top = rng.randint(0, image_height - crop_height)
    return left, top, left + crop_width, top + crop_height


def region_around(box: Box, image_size: tuple[int, int]) -> Box:
    """The box, extended to BLOCK_GRID: the compression blocks land where they would in the whole image."""
    left, top, right, bottom = box
    return (
        left // BLOCK_GRID * BLOCK_GRID,
        top // BLOCK_GRID * BLOCK_GRID,
        min(image_size[0], (right + BLOCK_GRID - 1) // BLOCK_GRID * BLOCK_GRID),
        min(image_size[1], (bottom + BLOCK_GRID - 1) // BLOCK_GRID * BLOCK_GRID),
    )


class CompressionDataset(Dataset):
    """Returns (image, label): a randomly compressed crop in [-1, 1], and the index of its class in classes."""

    def __init__(
        self,
        files: list[Path],
        classes: list[str],
        input_resolution: tuple[int, int],
        seed: int | None = None,
    ) -> None:
        self.files: list[Path] = files
        self.classes: list[str] = classes
        self.compressions: list[str] = [name for name in classes if name in COMPRESSIONS]
        self.input_resolution: tuple[int, int] = input_resolution
        self.seed: int | None = seed  # when set, an image gets the same treatment at every epoch

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        rng = random.Random() if self.seed is None else random.Random(f"{self.seed}-{index}")
        label = rng.randrange(len(self.classes))
        compressions = pick_compressions(self.classes[label], self.compressions, rng)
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
        return TF.to_tensor(image) * 2 - 1, label


def load_dataloaders(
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

    train_dataset = CompressionDataset(files[validation_size:], model.classes, model.input_resolution)
    validation_dataset = CompressionDataset(
        files[:validation_size], model.classes, model.input_resolution, seed=general.split_seed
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
            train_loader, train_dataset.files, model.classes, model.input_resolution, general.crops_cache_dir, device
        )
    # train_loader.to(device)
    # validation_loader.to(device)
    return train_loader, validation_loader

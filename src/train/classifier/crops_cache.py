"""Keeps the prepared training crops on disk, so that the next trainings don't have to compress the images again.

One set = every training image prepared once = one epoch. Epoch 1 uses set 1, epoch 2 uses set 2...
The first training to reach an epoch prepares its set and saves it, the next ones only read it.
"""
import hashlib
import os
import shutil
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from src.logger import get_logger

SRC_DIR: Path = Path(__file__).resolve().parents[2]

# The code that decides what a crop looks like: any change in it starts a new cache
PREPARATION_CODE: list[Path] = [
    SRC_DIR / "train" / "classifier" / "dataloader.py",
    *sorted((SRC_DIR / "dataloaders").glob("*.py")),
]
PREPARATION_LIBRARIES: list[str] = ["pillow", "pillow-heif", "torchvision"]

FREE_SPACE_MARGIN: int = 10 * 1024 ** 3  # bytes always left free on the disk

Batch = tuple[Tensor, Tensor]


def cache_key(
    files: list[Path],
    classes: list[str],
    input_resolution: tuple[int, int],
    extra_code: tuple[Path, ...] = (),
) -> str:
    """A short id that changes as soon as the crops would no longer be the same kind: images, classes, size or code."""
    digest = hashlib.sha256()
    digest.update(repr((classes, input_resolution)).encode())
    for library in PREPARATION_LIBRARIES:
        digest.update(f"{library}={version(library)}".encode())
    for path in [*PREPARATION_CODE, *extra_code]:
        digest.update(path.name.encode() + path.read_bytes().replace(b"\r\n", b"\n"))  # git may change the line endings
    for path in sorted(files):
        stats = path.stat()
        digest.update(f"{path}|{stats.st_size}|{stats.st_mtime_ns}".encode())
    return digest.hexdigest()[:12]


class CachedTrainLoader:
    """Used like the DataLoader it wraps. Call set_epoch before each epoch, to choose the set."""

    def __init__(self, loader: DataLoader, cache_dir: Path, device: torch.device) -> None:
        self.loader: DataLoader = loader
        self.cache_dir: Path = cache_dir
        self.device: torch.device = device
        self.epoch: int = 0

    def __len__(self) -> int:
        return len(self.loader)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def set_path(self) -> Path:
        return self.cache_dir / f"set_{self.epoch + 1}.pt"

    def __iter__(self) -> Iterator[Batch]:
        if self.set_path().exists():
            return self.read_set()
        return self.prepare_set()

    def read_set(self) -> Iterator[Batch]:
        """The saved crops in a new random order, straight from the memory of the device."""
        crops: dict[str, Tensor] = torch.load(self.set_path())
        images: Tensor = crops["images"].to(self.device)
        labels: Tensor = crops["labels"].to(self.device)
        order: Tensor = torch.randperm(len(labels)).to(self.device)
        for indexes in order.split(self.loader.batch_size):
            yield images[indexes].float() / 255 * 2 - 1, labels[indexes]

    def prepare_set(self) -> Iterator[Batch]:
        """The normal slow way, saving the crops at the end. An interrupted epoch saves nothing."""
        images_seen: list[Tensor] = []
        labels_seen: list[Tensor] = []
        for images, labels in self.loader:
            # Back to the 0-255 values of the image, 4 times smaller than floats. Nothing is lost
            images_seen.append(((images + 1) / 2 * 255).round().to(torch.uint8))
            labels_seen.append(labels.clone())
            yield images, labels
        self.save_set(torch.cat(images_seen), torch.cat(labels_seen))

    def save_set(self, images: Tensor, labels: Tensor) -> None:
        logger = get_logger()
        temporary_path: Path = self.set_path().with_suffix(f".{os.getpid()}.tmp")
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(self.cache_dir).free < images.numel() + FREE_SPACE_MARGIN:
                logger.warning("Not enough disk space to cache the crops of epoch %d", self.epoch + 1)
                return
            torch.save({"images": images, "labels": labels}, temporary_path)
            temporary_path.replace(self.set_path())  # the final name only ever holds a complete set
        except OSError as error:  # the cache is a bonus: never stop a training for it
            logger.warning("Could not cache the crops of epoch %d: %s", self.epoch + 1, error)
            temporary_path.unlink(missing_ok=True)


def cached_train_loader(
    loader: DataLoader,
    files: list[Path],
    classes: list[str],
    input_resolution: tuple[int, int],
    crops_cache_dir: Path,
    device: torch.device,
    extra_code: tuple[Path, ...] = (),  # files to watch on top of PREPARATION_CODE, for this loader only
) -> CachedTrainLoader:
    logger = get_logger()
    cache_dir: Path = crops_cache_dir / cache_key(files, classes, input_resolution, extra_code)
    logger.info("Crops cache: %s (%d epochs ready)", cache_dir, len(list(cache_dir.glob("set_*.pt"))))
    for other in sorted(crops_cache_dir.glob("*/")):
        if other != cache_dir:
            logger.warning("Crops cache made with other images or settings, delete it if you no longer need it: %s", other)
    return CachedTrainLoader(loader, cache_dir, device)

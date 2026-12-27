import argparse
from pathlib import Path
from dataclasses import asdict, dataclass

@dataclass
class ParsedArgs:
    config: Path
    model: Path | None
    model_arch: str | None
    epochs: int
    start_epoch: int | None
    device: str | None
    workers: int
    list_model_archs: bool
    dry_run: bool

    def to_flat_dict(self) -> dict:
        return asdict(self)


def parse_args() -> ParsedArgs:
    parser = argparse.ArgumentParser(
        description="Train a model"
    )

    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "classifier_train_config.yml",
        help="Path to YAML configuration"
    )
    parser.add_argument(
        "--model", "-m",
        type=Path,
        default=None,
        help="Weights to start from. The architecture is guessed from the file, unless --model-arch is set"
    )
    parser.add_argument(
        "--model-arch", "-a",
        type=str,
        default=None,
        help="Architecture to train (see --list-model-archs). Alone: from scratch. With --model: the weights are loaded "
             "into this architecture, or it fails. A model with more residual blocks accepts a smaller one"
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        help="Number of additional epochs to train"
    )
    parser.add_argument(
        "--start-epoch",
        type=int,
        help="Completed epochs (default: 0)",
        default=0
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "rocm"])
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=6,
        help="Processes preparing the training images (default: 6). More workers train faster, as long as the GPU "
             "is waiting for images, but each one uses about 1.2 GB of RAM: lower it if you use the PC meanwhile"
    )
    parser.add_argument("--list-model-archs", action="store_true", help="List architectures and exit")
    parser.add_argument("--dry-run", action="store_true", help="Check configuration, models and dataset without training")

    parsed_args: argparse.Namespace = parser.parse_args()
    if not parsed_args.list_model_archs:
        if parsed_args.epochs is None or parsed_args.epochs <= 0:
            parser.error("--epochs must be positive")
        if parsed_args.start_epoch is not None and parsed_args.start_epoch < 0:
            parser.error("--start-epoch must be nonnegative")
        if parsed_args.workers < 0:
            parser.error("--workers must be nonnegative")

    args = ParsedArgs(
        config=parsed_args.config,
        model=parsed_args.model,
        model_arch=parsed_args.model_arch,
        epochs=parsed_args.epochs,
        start_epoch=parsed_args.start_epoch,
        device=parsed_args.device,
        workers=parsed_args.workers,
        list_model_archs=parsed_args.list_model_archs,
        dry_run=parsed_args.dry_run,
    )

    return args

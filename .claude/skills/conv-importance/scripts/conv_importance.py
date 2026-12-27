"""How much each convolution branch of a trained classifier matters. See ../SKILL.md. Read only."""
import argparse
import sys
import tempfile
from pathlib import Path

PROJECT_DIR: Path = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_DIR))

import mlflow
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.config import load_config
from src.config.schema import ConfigGeneral
from src.models.classifiers import AClassifierModel, load_model
from src.train.classifier import MODEL_CATEGORY
from src.train.classifier.dataloader import load_dataloaders
from src.train.classifier.loop import EXPERIMENT_NAME

REFERENCE_CHANNELS: int = 32  # the second score is "per 32 channels"

Batches = list[tuple[Tensor, Tensor]]
Scores = tuple[Tensor, Tensor]  # for each validation image: its loss, and 1 if well classified, else 0


def mlflow_runs() -> list[mlflow.entities.Run]:
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    return list(client.search_runs([experiment.experiment_id], max_results=1000)) if experiment else []


def epoch_of(path: str | Path) -> int:
    return int(Path(path).stem.removeprefix("epoch_"))


def find_checkpoints(general: ConfigGeneral, run_name: str, epoch_count: int, download_dir: Path) -> list[Path]:
    """The last checkpoints of the run, from the local folder, or from MLflow when it has been wiped."""
    local = sorted((general.checkpoint_dir / MODEL_CATEGORY / run_name).glob("epoch_*.pth"), key=epoch_of)
    if local:
        return local[-epoch_count:]
    client = mlflow.MlflowClient()
    for run in mlflow_runs():
        if run.info.run_name == run_name:
            names = [item.path for item in client.list_artifacts(run.info.run_id) if item.path.startswith("epoch_")]
            return [
                Path(client.download_artifacts(run.info.run_id, name, str(download_dir)))
                for name in sorted(names, key=epoch_of)[-epoch_count:]
            ]
    return []


def first_convolution(branch: nn.Module) -> nn.Conv2d | None:
    return next((layer for layer in branch.modules() if isinstance(layer, nn.Conv2d)), None)


def channels_text(branch: nn.Module) -> str:
    """Output channels of every convolution of the branch. Example: "32>64" """
    return ">".join(str(layer.out_channels) for layer in branch.modules() if isinstance(layer, nn.Conv2d))


def score(model: AClassifierModel, batches: Batches) -> Scores:
    logits = torch.cat([model(images) for images, _ in batches])
    labels = torch.cat([labels for _, labels in batches])
    return nn.functional.cross_entropy(logits, labels, reduction="none"), (logits.argmax(dim=1) == labels).float()


def score_without(model: AClassifierModel, branch: nn.Module, batches: Batches) -> Scores:
    """The scores when the branch always gives its average output, whatever the image."""
    average = torch.cat([branch(images) for images, _ in batches]).mean(dim=0, keepdim=True)
    hook = branch.register_forward_hook(lambda module, inputs, output: average.expand_as(output))
    try:
        return score(model, batches)
    finally:
        hook.remove()


def mean_and_margin(values: Tensor) -> tuple[float, float]:
    return values.mean().item(), values.std().item() / len(values) ** 0.5


def analyze(checkpoints: list[Path], batches: Batches, device: torch.device) -> None:
    normal: list[Scores] = []
    without: dict[str, list[Scores]] = {}
    for path in checkpoints:
        model = load_model(path, device)
        branches = {name: module for name, module in model.named_children() if first_convolution(module) is not None}
        with torch.inference_mode():
            normal.append(score(model, batches))
            for name, branch in branches.items():
                without.setdefault(name, []).append(score_without(model, branch, batches))

    # Each image is averaged over the epochs first, so that the margin only counts the images
    def average(scores: list[Scores]) -> Scores:
        return torch.stack([loss for loss, _ in scores]).mean(dim=0), torch.stack([hit for _, hit in scores]).mean(dim=0)

    normal_loss, normal_hits = average(normal)
    print(f"\n{model.name}, epochs {[epoch_of(path) for path in checkpoints]}, {len(normal_hits)} validation images")
    print(f"Normal: accuracy {normal_hits.mean():.2%}, loss {normal_loss.mean():.4f}")
    print(f"{'branch':<16}{'kernel':>8}{'channels':>10}{'accuracy lost':>18}{f'per {REFERENCE_CHANNELS} channels':>20}{'loss added':>18}")

    rows: list[tuple[float, str]] = []
    for name, scores in without.items():
        loss, hits = average(scores)
        lost, lost_margin = mean_and_margin((normal_hits - hits) * 100)
        added, added_margin = mean_and_margin(loss - normal_loss)
        convolution = first_convolution(branches[name])
        weight = REFERENCE_CHANNELS / convolution.out_channels
        kernel = "x".join(map(str, convolution.kernel_size))
        rows.append((lost, (
            f"{name:<16}{kernel:>8}{channels_text(branches[name]):>10}"
            f"{f'{lost:+.2f} ±{lost_margin:.2f}':>18}{f'{lost * weight:+.2f} ±{lost_margin * weight:.2f}':>20}"
            f"{f'{added:+.4f} ±{added_margin:.4f}':>18}"
        )))
    for _, row in sorted(rows, reverse=True):
        print(row)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="MLflow run names (default: the latest local run)")
    parser.add_argument("--epochs", type=int, default=3, help="Number of last checkpoints to average (default: 3)")
    parser.add_argument("--workers", type=int, default=12, help="Processes preparing the validation images (default: 12)")
    parser.add_argument("--list", action="store_true", help="List the runs and their model, then exit")
    args = parser.parse_args()

    general = load_config(PROJECT_DIR / "classifier_train_config.yml").general
    general.dataset_path = (PROJECT_DIR / general.dataset_path).resolve()
    general.checkpoint_dir = PROJECT_DIR / general.checkpoint_dir
    general.crops_cache_dir = None  # only the validation images are used here
    general.validation_workers = args.workers
    mlflow.set_tracking_uri(general.mlflow_tracking_uri)

    if args.list:
        for run in mlflow_runs():
            print(f"{run.info.run_name:<28}{run.data.params.get('model.name', '?'):<20}{run.info.status}")
        return

    runs: list[str] = args.runs
    if not runs:
        folders = [path for path in (general.checkpoint_dir / MODEL_CATEGORY).glob("*/") if any(path.glob("epoch_*.pth"))]
        if not folders:
            parser.error("no local run found, give a run name (see --list)")
        runs = [max(folders, key=lambda folder: max(path.stat().st_mtime for path in folder.glob("epoch_*.pth"))).name]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batches: Batches | None = None
    with tempfile.TemporaryDirectory() as download_dir:
        for run_name in runs:
            checkpoints = find_checkpoints(general, run_name, args.epochs, Path(download_dir) / run_name)
            if not checkpoints:
                print(f"\nNo checkpoint found for the run {run_name} (see --list)")
                continue
            if batches is None:  # the same images for every run: all the models take the same crop size and classes
                loader: DataLoader = load_dataloaders(general, 0, load_model(checkpoints[-1], device), device)[1]
                batches = [(images.to(device), labels.to(device)) for images, labels in loader]
            print(f"\n=== {run_name} ===")
            analyze(checkpoints, batches, device)


if __name__ == "__main__":
    main()

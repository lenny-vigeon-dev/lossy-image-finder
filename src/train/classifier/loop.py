from pathlib import Path

import torch
import mlflow
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from src.logger import get_logger, setup_logging
from src.config import Config
from src.config.schema import ConfigGeneral
from src.config.argparse import ParsedArgs
from src.models.classifiers import AClassifierModel
from src.train.classifier import MODEL_CATEGORY
from src.train.classifier.crops_cache import CachedTrainLoader
from src.train.classifier.checkpoints import checkpoint_path, copy_checkpoints_to_mlflow, wipe_old_checkpoints
from src.train.classifier.epoch_log import print_and_log, start_epoch_log
from src.train.classifier.report import confusion_matrix, format_accuracy_table, format_confusion_matrix, dictifyAccuracy

EXPERIMENT_NAME: str = "Compression Classifier"

def start_mlflow_run(
    model: AClassifierModel,
    args: ParsedArgs,
    conf: Config
) -> str:
    """Start the MLflow run, log its parameters, and return the run name used for saved files."""
    logger = get_logger()
    mlflow.set_tracking_uri(conf.general.mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    run = mlflow.start_run()
    mlflow.log_params(
        {
            "model.name": model.name,
            "model.description": model.description,
            "model.classes": str(model.classes),
            "model.input_resolution": str(model.input_resolution),
        } |
        conf.to_flat_dict() | args.to_flat_dict()
    )
    logger.info("MLflow run %s (%s)", run.info.run_name, run.info.run_id)
    return f"{model.name.lower().replace(' ', '_')}-{run.info.run_name}", run.info.run_name

def save_epoch(
    model: AClassifierModel,
    model_name: str,
    general: ConfigGeneral,
    run_name: str,
    epoch: int
) -> None:
    """Save this epoch's model on disk. MLflow gets its copies at the end of the training."""
    checkpoint_dir = general.checkpoint_dir / MODEL_CATEGORY / run_name
    models_dir = general.models_dir / MODEL_CATEGORY / general.dataset_path.name
    for directory in (checkpoint_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    torch.save({"model": model.state_dict()}, checkpoint_path(checkpoint_dir, epoch + 1))
    torch.save({"model": model.state_dict()}, Path(str(models_dir) + "/" + model_name + ".pth"))

def train_one_epoch(
    model: AClassifierModel,
    dataloader: DataLoader | CachedTrainLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    description: str,
) -> tuple[float, float, Tensor]:
    model.train()

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    class_count: int = len(model.classes)
    confusion: Tensor = torch.zeros(class_count, class_count, dtype=torch.long, device=device)
    progress = tqdm(dataloader, desc=description, unit="batch")

    for images, labels in progress:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits: Tensor = model(images)
        loss: Tensor = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size: int = labels.size(0)
        total_loss += loss.item() * batch_size
        predictions: Tensor = logits.argmax(dim=1)
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
        confusion += confusion_matrix(labels, predictions, class_count)
        progress.set_postfix(loss=f"{total_loss / total_samples:.4f}", accuracy=f"{total_correct / total_samples:.2%}")

    if total_samples == 0:
        raise ValueError("The training dataloader is empty.")

    average_loss: float = total_loss / total_samples
    accuracy: float = total_correct / total_samples

    return average_loss, accuracy, confusion


def precompute_batches(dataloader: DataLoader, description: str) -> list[tuple[Tensor, Tensor]]:
    """Every (images, labels) batch, kept in RAM. Only for data that is the same at every epoch, like the validation."""
    return [(images, labels) for images, labels in tqdm(dataloader, desc=description, unit="batch")]


def validate(
    model: AClassifierModel,
    batches: list[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device,
    description: str,
) -> tuple[float, float, Tensor]:
    model.eval()

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    class_count: int = len(model.classes)
    confusion: Tensor = torch.zeros(class_count, class_count, dtype=torch.long, device=device)
    progress = tqdm(batches, desc=description, unit="batch")

    with torch.inference_mode():
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)

            logits: Tensor = model(images)
            loss: Tensor = criterion(logits, labels)

            batch_size: int = labels.size(0)
            total_loss += loss.item() * batch_size
            predictions: Tensor = logits.argmax(dim=1)
            total_correct += (predictions == labels).sum().item()
            total_samples += batch_size
            confusion += confusion_matrix(labels, predictions, class_count)
            progress.set_postfix(loss=f"{total_loss / total_samples:.4f}", accuracy=f"{total_correct / total_samples:.2%}")

    if total_samples == 0:
        raise ValueError("The validation dataloader is empty.")

    average_loss: float = total_loss / total_samples
    accuracy: float = total_correct / total_samples

    return average_loss, accuracy, confusion


def train(
    model: AClassifierModel,
    train_loader: DataLoader | CachedTrainLoader,
    validation_loader: DataLoader,
    device: torch.device,
    args: ParsedArgs,
    conf: Config
) -> None:
    logger = get_logger()

    criterion: nn.Module = nn.CrossEntropyLoss()
    optimizer: Optimizer = AdamW(model.parameters(), lr=conf.general.learning_rate)

    best_validation_loss: float = float("inf")
    best_epoch: int = 0
    saved_epochs: list[int] = []
    first_epoch: bool = True

    # The validation images never change: they are compressed once here, instead of at every epoch
    validation_batches: list[tuple[Tensor, Tensor]] = precompute_batches(validation_loader, "Precomputing validation")

    end_epoch: int = args.start_epoch + args.epochs
    start_epoch_log(model.name, args.start_epoch + 1, end_epoch)
    model_name: str | None = None
    run_name: str | None = None
    runs_dir: Path = conf.general.checkpoint_dir / MODEL_CATEGORY
    status: str = "FAILED"  # so a crashed run doesn't stay RUNNING in MLflow

    try:
        for epoch in range(args.start_epoch, end_epoch):
            if isinstance(train_loader, CachedTrainLoader):
                train_loader.set_epoch(epoch)
            train_loss, train_accuracy, train_confusion = train_one_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                description=f"Epoch {epoch + 1}/{end_epoch} [train]",
            )

            validation_loss, validation_accuracy, validation_confusion = validate(
                model=model,
                batches=validation_batches,
                criterion=criterion,
                device=device,
                description=f"Epoch {epoch + 1}/{end_epoch} [validation]",
            )

            print(f"\nEpoch {epoch + 1}/{end_epoch} - Accuracy per class")
            print(format_accuracy_table(model.classes, train_confusion, validation_confusion))
            print_and_log(f"\nEpoch {epoch + 1}/{end_epoch} - Confusion matrix (train / validation)")
            print_and_log(format_confusion_matrix(model.classes, train_confusion, validation_confusion) + "\n")

            if first_epoch:
                first_epoch = False
                model_name, run_name = start_mlflow_run(model, args, conf)
                wipe_old_checkpoints(runs_dir, args.model)
            mlflow.log_metrics({
                "TrainCrossEntropyLoss": train_loss,
                "TrainAccuracy": train_accuracy,
                "ValidationCrossEntropyLoss": validation_loss,
                "ValidationAccuracy": validation_accuracy,
            } |
            dictifyAccuracy(model.classes, train_confusion, validation_confusion)
            , step=epoch)

            save_epoch(model, model_name, conf.general, run_name, epoch)
            saved_epochs.append(epoch + 1)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch + 1
        status = "FINISHED"
    except KeyboardInterrupt:
        status = "KILLED"
        raise
    finally:  # also after a crash or Ctrl+C: the checkpoints made so far are kept
        try:
            if saved_epochs:
                copy_checkpoints_to_mlflow(runs_dir / run_name, saved_epochs, best_epoch)
        finally:
            mlflow.end_run(status)  # no-op when no run was started
    logger.info("Training complete")

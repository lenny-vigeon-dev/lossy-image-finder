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
from src.train.classifier.report import confusion_matrix, format_confusion_matrix
from src.train.classifier.report_multilabel import (
    answer_sums,
    average_answers,
    format_answer_table,
    format_exact_confusion_matrix,
    format_mix_table,
    format_summary,
    format_yes_no_table,
    gap_metrics,
    metrics,
    to_combinations,
    to_single_label_confusion,
)
from src.train.classifier.loop import precompute_batches, start_mlflow_run, save_epoch

def train_one_epoch(
    model: AClassifierModel,
    dataloader: DataLoader | CachedTrainLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    description: str,
) -> tuple[float, Tensor, Tensor]:
    model.train()

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    combination_count: int = 2 ** len(model.classes)  # every possible answer, from clean to all the compressions
    confusion: Tensor = torch.zeros(combination_count, combination_count, dtype=torch.long, device=device)
    sums: Tensor = torch.zeros(2, 2, len(model.classes), device=device)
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
        real: Tensor = to_combinations(labels)
        predicted: Tensor = to_combinations(logits > 0)  # same as sigmoid > 50%
        total_correct += (predicted == real).sum().item()
        total_samples += batch_size
        confusion += confusion_matrix(real, predicted, combination_count)
        sums += answer_sums(logits.detach(), labels)
        progress.set_postfix(loss=f"{total_loss / total_samples:.4f}", exact=f"{total_correct / total_samples:.2%}")

    if total_samples == 0:
        raise ValueError("The training dataloader is empty.")

    return total_loss / total_samples, confusion, average_answers(sums)


def validate(
    model: AClassifierModel,
    batches: list[tuple[Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device,
    description: str,
) -> tuple[float, Tensor, Tensor]:
    model.eval()

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    combination_count: int = 2 ** len(model.classes)  # every possible answer, from clean to all the compressions
    confusion: Tensor = torch.zeros(combination_count, combination_count, dtype=torch.long, device=device)
    sums: Tensor = torch.zeros(2, 2, len(model.classes), device=device)
    progress = tqdm(batches, desc=description, unit="batch")

    with torch.inference_mode():
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)

            logits: Tensor = model(images)
            loss: Tensor = criterion(logits, labels)

            batch_size: int = labels.size(0)
            total_loss += loss.item() * batch_size
            real: Tensor = to_combinations(labels)
            predicted: Tensor = to_combinations(logits > 0)  # same as sigmoid > 50%
            total_correct += (predicted == real).sum().item()
            total_samples += batch_size
            confusion += confusion_matrix(real, predicted, combination_count)
            sums += answer_sums(logits.detach(), labels)
            progress.set_postfix(loss=f"{total_loss / total_samples:.4f}", exact=f"{total_correct / total_samples:.2%}")

    if total_samples == 0:
        raise ValueError("The validation dataloader is empty.")

    return total_loss / total_samples, confusion, average_answers(sums)


def train_multilabel(
    model: AClassifierModel,
    train_loader: DataLoader | CachedTrainLoader,
    validation_loader: DataLoader,
    device: torch.device,
    args: ParsedArgs,
    conf: Config
) -> None:
    logger = get_logger()

    criterion: nn.Module = nn.BCEWithLogitsLoss()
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
            train_loss, train_confusion, train_answers = train_one_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                description=f"Epoch {epoch + 1}/{end_epoch} [train]",
            )

            validation_loss, validation_confusion, validation_answers = validate(
                model=model,
                batches=validation_batches,
                criterion=criterion,
                device=device,
                description=f"Epoch {epoch + 1}/{end_epoch} [validation]",
            )

            single_label_confusions: list[Tensor] = [
                to_single_label_confusion(confusion, len(model.classes)) for confusion in (train_confusion, validation_confusion)
            ]
            print(f"\nEpoch {epoch + 1}/{end_epoch}")
            print(format_summary(model.classes, train_confusion, validation_confusion))
            print("\nYes / no per compression")
            print(format_yes_no_table(model.classes, train_confusion, validation_confusion))
            print_and_log(f"\nEpoch {epoch + 1}/{end_epoch} - Average answer (validation)")
            print_and_log(format_answer_table(model.classes, validation_answers))
            print_and_log("\nConfusion matrix like V3 (train / validation)")
            print_and_log(format_confusion_matrix(model.classes + ["clean", "mix"], *single_label_confusions))
            print_and_log("\nMix exactness (validation)")
            print_and_log(format_mix_table(model.classes, validation_confusion))
            print_and_log("\nExact confusion matrix (train/validation)")
            print_and_log(format_exact_confusion_matrix(model.classes, train_confusion, validation_confusion) + "\n")

            if first_epoch:
                first_epoch = False
                model_name, run_name = start_mlflow_run(model, args, conf)
                wipe_old_checkpoints(runs_dir, args.model)
            mlflow.log_metrics({
                "TrainBCELoss": train_loss,
                "ValidationBCELoss": validation_loss,
            } |
            metrics(model.classes, train_confusion, validation_confusion) |
            gap_metrics(model.classes, train_answers, validation_answers)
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

import torch
from torch import Tensor

RESET: str = "\033[0m"
BLUE: str = "\033[38;2;80;160;255m"
GRAY: str = "\033[90m"


def confusion_matrix(labels: Tensor, predictions: Tensor, class_count: int) -> Tensor:
    """Image counts, shape (class_count, class_count): one row per real class, one column per predicted class."""
    pairs = labels * class_count + predictions  # one distinct number per (label, prediction) pair
    return torch.bincount(pairs, minlength=class_count ** 2).reshape(class_count, class_count)


def gradient(score: float) -> str:
    """Terminal color from red (0) through yellow (0.5) to green (1)."""
    red = round(255 * min(1.0, 2 * (1 - score)))
    green = round(255 * min(1.0, 2 * score))
    return f"\033[38;2;{red};{green};60m"


def accuracy_cell(correct: int, total: int, width: int) -> str:
    """Example: 3 correct out of 4 -> "75.00%" in yellow-green. Blue when every image is correct."""
    if total == 0:
        return f"{GRAY}{'-':>{width}}{RESET}"
    color = BLUE if correct == total else gradient(correct / total)
    return f"{color}{f'{correct / total:.2%}':>{width}}{RESET}"


def mistake_cell(mistakes: int, total: int, width: int) -> str:
    """Share of a class mistaken for another one: green when rare, red when frequent, a gray 0% when it never happens.
    "-" only when there is no image of this class."""
    if total == 0:
        return f"{GRAY}{'-':>{width}}{RESET}"
    if mistakes == 0:
        return f"{GRAY}{'0%':>{width}}{RESET}"
    return f"{gradient(1 - mistakes / total)}{f'{mistakes / total:.2%}':>{width}}{RESET}"


def accuracy_per_class(classes: list[str], confusion: Tensor) -> dict[str, tuple[int, int]]:
    """(correct, total) image counts of each class, plus "TOTAL". Example: {"jpeg": (3, 4), "clean": (1, 2), "TOTAL": (4, 6)}"""
    rows: list[list[int]] = confusion.tolist()
    counts: dict[str, tuple[int, int]] = {name: (rows[index][index], sum(rows[index])) for index, name in enumerate(classes)}
    counts["TOTAL"] = (int(confusion.trace()), int(confusion.sum()))
    return counts

def dictifyAccuracy(
    classes: list[str],
    train_confusion: Tensor,
    validation_confusion: Tensor
) -> dict[str, float]:
    final_dict: dict[str, float] = {}

    train_dict = accuracy_per_class(classes, train_confusion)
    val_dict = accuracy_per_class(classes, validation_confusion)

    for k, (correct, total) in train_dict.items():
        final_dict["Train" + k] = correct / max(total, 1)
    for k, (correct, total) in val_dict.items():
        final_dict["Validation" + k] = correct / max(total, 1)
    return final_dict


def format_accuracy_table(classes: list[str], train_confusion: Tensor, validation_confusion: Tensor) -> str:
    train_counts = accuracy_per_class(classes, train_confusion)
    validation_counts = accuracy_per_class(classes, validation_confusion)

    name_width = max(len(name) for name in ["Class", *train_counts])
    header = f"{'Class':<{name_width}} | {'Train':>10} | {'Validation':>10}"
    separator = "-" * len(header)

    lines = [header, separator]
    for name in train_counts:
        if name == "TOTAL":
            lines.append(separator)
        train_cell = accuracy_cell(*train_counts[name], 10)
        validation_cell = accuracy_cell(*validation_counts[name], 10)
        lines.append(f"{name:<{name_width}} | {train_cell} | {validation_cell}")
    return "\n".join(lines)


def format_confusion_matrix(classes: list[str], train_confusion: Tensor, validation_confusion: Tensor) -> str:
    """How the images of each real class were predicted, train / validation. Each row adds up to 100% for each."""
    corner = "Real \\ Predicted"
    name_width = max(len(name) for name in classes + [corner])
    cell_width = len("100.00% / 100.00%")
    header = f"{corner:<{name_width}} | " + " | ".join(f"{name:^{cell_width}}" for name in classes)

    lines = [header, "-" * len(header)]
    for real, rows in enumerate(zip(train_confusion.tolist(), validation_confusion.tolist())):
        cells = [
            " / ".join((accuracy_cell if predicted == real else mistake_cell)(row[predicted], sum(row), 7) for row in rows)
            for predicted in range(len(classes))
        ]
        lines.append(f"{classes[real]:<{name_width}} | " + " | ".join(cells))
    return "\n".join(lines)

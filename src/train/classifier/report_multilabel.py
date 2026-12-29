"""Scores of the models that answer yes or no for each compression.

A list of compressions is stored as one number, its combination: each compression has a value (jpeg 1, webp 2, hevc 4,
av1 8) and the values are added. Example: jpeg + av1 = 9, clean = 0.
Every score comes from one confusion matrix of these combinations: one row per real one, one column per predicted one.
"""
import torch
from torch import Tensor

from src.train.classifier.report import GRAY, RESET, accuracy_cell, dictifyAccuracy, gradient, mistake_cell

Count = tuple[int, int]  # correct, total


def to_combinations(answers: Tensor) -> Tensor:
    """(batch, compressions) yes/no answers -> (batch,) combinations. Example: [[1, 0, 0, 1]] -> [9]"""
    values = 2 ** torch.arange(answers.size(1), device=answers.device)
    return (answers.long() * values).sum(dim=1)


def positions(combination: int) -> list[int]:
    """The compressions of a combination. Example: 9 -> [0, 3]"""
    return [index for index in range(combination.bit_length()) if combination >> index & 1]


def ratio(count: Count) -> float:
    return count[0] / max(count[1], 1)


def to_single_label_confusion(confusion: Tensor, compression_count: int) -> Tensor:
    """The confusion matrix V1 to V3 would have: each compression, then clean (no yes), then mix (two yes or more)."""
    clean, mix = compression_count, compression_count + 1
    classes: list[int] = []
    for combination in range(confusion.size(0)):
        found = positions(combination)
        classes.append(clean if not found else mix if len(found) > 1 else found[0])
    index = torch.tensor(classes)
    folded = torch.zeros(compression_count + 2, compression_count + 2, dtype=torch.long)
    return folded.index_put_((index[:, None], index[None, :]), confusion.cpu(), accumulate=True)


def exact_count(confusion: Tensor) -> Count:
    """Images with every compression right."""
    return int(confusion.trace()), int(confusion.sum())


def yes_no_counts(compressions: list[str], confusion: Tensor) -> dict[str, tuple[Count, Count]]:
    """For each compression: (found, images with it), (left alone, images without it). Same for "clean"."""
    rows = confusion.cpu()
    combinations = torch.arange(rows.size(0))
    has = {name: (combinations >> index & 1).bool() for index, name in enumerate(compressions)}
    has["clean"] = combinations == 0
    return {
        name: (
            (int(rows[yes][:, yes].sum()), int(rows[yes].sum())),
            (int(rows[~yes][:, ~yes].sum()), int(rows[~yes].sum())),
        )
        for name, yes in has.items()
    }


def optimistic_count(compressions: list[str], confusion: Tensor) -> Count:
    """Every yes/no counts for one: 1 0 0 0 instead of 1 0 0 1 is 3 out of 4. Always answering no gives about 71%."""
    counts = yes_no_counts(compressions, confusion)
    pairs = [count for name in compressions for count in counts[name]]
    return sum(correct for correct, _ in pairs), sum(total for _, total in pairs)


def mix_counts(confusion: Tensor, sizes: list[int]) -> dict[str, int]:
    """The real mixes of these numbers of compressions, and what the answer was for the ones seen as mixes."""
    counts = {"images": 0, "seen": 0, "exact": 0, "missing": 0, "extra": 0, "both": 0}
    for real, row in enumerate(confusion.tolist()):
        if len(positions(real)) not in sizes:
            continue
        counts["images"] += sum(row)
        for predicted, count in enumerate(row):
            if len(positions(predicted)) < 2:
                continue
            missing, extra = real & ~predicted, predicted & ~real
            kind = "both" if missing and extra else "missing" if missing else "extra" if extra else "exact"
            counts["seen"] += count
            counts[kind] += count
    return counts


def mix_exactness(compressions: list[str], confusion: Tensor) -> Count:
    """Among the mixes seen as mixes, those with exactly the right compressions."""
    counts = mix_counts(confusion, list(range(2, len(compressions) + 1)))
    return counts["exact"], counts["seen"]


def metrics(compressions: list[str], train_confusion: Tensor, validation_confusion: Tensor) -> dict[str, float]:
    """For MLflow. Accuracy and the accuracy of each class have the names used by V1 to V3, to share their graphs."""
    single_label = [to_single_label_confusion(c, len(compressions)) for c in (train_confusion, validation_confusion)]
    result = dictifyAccuracy(compressions + ["clean", "mix"], *single_label)
    for prefix, confusion, single in zip(("Train", "Validation"), (train_confusion, validation_confusion), single_label):
        result[f"{prefix}Accuracy"] = ratio(exact_count(single))
        result[f"{prefix}ExactAccuracy"] = ratio(exact_count(confusion))
        result[f"{prefix}OptimisticAccuracy"] = ratio(optimistic_count(compressions, confusion))
        result[f"{prefix}MixExactness"] = ratio(mix_exactness(compressions, confusion))
        for name, (yes, no) in yes_no_counts(compressions, confusion).items():
            result[f"{prefix}{name}Yes"] = ratio(yes)
            result[f"{prefix}{name}No"] = ratio(no)
    return result


def answer_sums(logits: Tensor, labels: Tensor) -> Tensor:
    """To add up over the batches, shape (2, 2, compressions): the sum of the answers (0 to 1) and the number of images,
    each for the images with the compression, then for the ones without it."""
    answers = logits.sigmoid()
    without = 1 - labels
    return torch.stack([
        torch.stack([(answers * labels).sum(dim=0), (answers * without).sum(dim=0)]),
        torch.stack([labels.sum(dim=0), without.sum(dim=0)]),
    ])


def average_answers(sums: Tensor) -> Tensor:
    """Shape (2, compressions): the average answer on the images with the compression, then on the ones without it."""
    return sums[0] / sums[1].clamp(min=1)


def gap_metrics(compressions: list[str], train_answers: Tensor, validation_answers: Tensor) -> dict[str, float]:
    """For MLflow: average answer with the compression - without it. 0 = can't see it, 1 = perfect."""
    result: dict[str, float] = {}
    for prefix, answers in (("Train", train_answers), ("Validation", validation_answers)):
        for name, gap in zip(compressions, (answers[0] - answers[1]).tolist()):
            result[f"{prefix}{name}Gap"] = gap
    return result


def format_answer_table(compressions: list[str], answers: Tensor) -> str:
    """The percentages before they become yes or no: they move long before the first answer above 50%."""
    header = f"{'Compression':<11} | Images with it | Images without it |   Gap"
    lines = [header, "-" * len(header)]
    for name, present, absent in zip(compressions, *answers.tolist()):
        lines.append(f"{name:<11} | {present:>14.1%} | {absent:>17.1%} | {100 * (present - absent):>5.1f}")
    return "\n".join(lines)


def format_summary(compressions: list[str], train_confusion: Tensor, validation_confusion: Tensor) -> str:
    pair = (train_confusion, validation_confusion)
    rows = {
        "Like V3 (6 classes)": [exact_count(to_single_label_confusion(c, len(compressions))) for c in pair],
        "Exact match": [exact_count(c) for c in pair],
        "Optimistic": [optimistic_count(compressions, c) for c in pair],
    }
    header = f"{'Accuracy':<19} | {'Train':>10} | {'Validation':>10}"
    lines = [header, "-" * len(header)]
    for name, counts in rows.items():
        lines.append(f"{name:<19} | " + " | ".join(accuracy_cell(*count, 10) for count in counts))
    return "\n".join(lines)


def format_yes_no_table(compressions: list[str], train_confusion: Tensor, validation_confusion: Tensor) -> str:
    """yes = images with the compression where it was found, no = images without it where it was not."""
    train_counts = yes_no_counts(compressions, train_confusion)
    validation_counts = yes_no_counts(compressions, validation_confusion)
    header = f"{'Category':<8} | {'Train yes / no':^17} | {'Validation yes / no':^19}"
    separator = "-" * len(header)
    lines = [header, separator]
    for name in train_counts:
        if name == "clean":
            lines.append(separator)
        train_cell, validation_cell = (
            " / ".join(accuracy_cell(*count, 7) for count in counts[name]) for counts in (train_counts, validation_counts)
        )
        lines.append(f"{name:<8} | {train_cell} |  {validation_cell}")
    return "\n".join(lines)


def format_mix_table(compressions: list[str], confusion: Tensor) -> str:
    """Exact, missing, extra and both only count the mixes seen as mixes, and add up to 100%."""
    sizes = list(range(2, len(compressions) + 1))
    header = f"{'Real mix of':<14} | Images | Seen as mix |   Exact | Missing |   Extra |    Both"
    separator = "-" * len(header)
    lines = [header, separator]
    for name, wanted in [(f"{size} compressions", [size]) for size in sizes] + [("All", sizes)]:
        if name == "All":
            lines.append(separator)
        counts = mix_counts(confusion, wanted)
        mistakes = " | ".join(mistake_cell(counts[kind], counts["seen"], 7) for kind in ("missing", "extra", "both"))
        lines.append(
            f"{name:<14} | {counts['images']:>6} | {accuracy_cell(counts['seen'], counts['images'], 11)} | "
            f"{accuracy_cell(counts['exact'], counts['seen'], 7)} | {mistakes}"
        )
    return "\n".join(lines)


def exact_cell(train_row: list[int], validation_row: list[int], answer: int, right_answer: bool) -> str:
    """Example: " 61/64% ". Gray "-" = no image of this kind, gray 0 = never answered."""
    texts: list[str] = []
    colors: list[str] = []
    for row in (train_row, validation_row):
        total = sum(row)
        share = row[answer] / max(total, 1)
        texts.append(f"{100 * share:.0f}" if total else "-")
        never = total == 0 or (row[answer] == 0 and not right_answer)
        colors.append(GRAY if never else gradient(share if right_answer else 1 - share))
    return f"{colors[0]}{texts[0]:>3}{RESET}/{colors[1]}{texts[1] + '%':<4}{RESET}"


def format_exact_confusion_matrix(compressions: list[str], train_confusion: Tensor, validation_confusion: Tensor) -> str:
    """One row per real combination, one column per answer, train/validation in %. Each row adds up to 100% for each.
    Read the pairs on the train side: the validation only has about 15 images of each."""
    order = sorted(
        range(train_confusion.size(0)), key=lambda combination: (len(positions(combination)), positions(combination))
    )
    names = {c: "".join(compressions[index][0].upper() for index in positions(c)) or "clean" for c in order}
    legend = ", ".join(f"{name[0].upper()} = {name}" for name in compressions)
    header = f"{'Real':<5} {'images':>10} | " + " ".join(f"{names[c]:^8}" for c in order)
    lines = [legend, header, "-" * len(header)]
    pair = (train_confusion.tolist(), validation_confusion.tolist())
    for real in order:
        rows: list[list[int]] = [confusion[real] for confusion in pair]
        cells = [exact_cell(*rows, answer, answer == real) for answer in order]
        images = "/".join(str(sum(row)) for row in rows)
        lines.append(f"{names[real]:<5} {images:>10} | " + " ".join(cells))
    return "\n".join(lines)

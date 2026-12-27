import shutil
from pathlib import Path

import mlflow

from src.logger import get_logger

# Ages, in epochs, of the checkpoints kept in MLflow. After them: one every KEPT_INTERVAL epochs (50, 100, 150...)
KEPT_AGES: list[int] = [0, 1, 2, 3, 5, 10, 25]
KEPT_INTERVAL: int = 50

# Empty file written in a run's local folder once its checkpoints are in MLflow: the folder can then be wiped
COPIED_MARKER: str = "copied_to_mlflow"


def checkpoint_path(run_dir: Path, epoch: int) -> Path:
    return run_dir / f"epoch_{epoch}.pth"


def epochs_to_keep(saved_epochs: list[int], best_epoch: int) -> list[int]:
    """Example: epochs 1 to 100, best 93 -> [50, 75, 90, 93, 95, 97, 98, 99, 100]"""
    last_epoch: int = saved_epochs[-1]
    ages: list[int] = KEPT_AGES + list(range(KEPT_INTERVAL, last_epoch, KEPT_INTERVAL))
    wanted: set[int] = {last_epoch - age for age in ages} | {best_epoch}
    return sorted(wanted & set(saved_epochs))  # a resumed run doesn't have the epochs before its start


def copy_checkpoints_to_mlflow(run_dir: Path, saved_epochs: list[int], best_epoch: int) -> None:
    """Copy the epochs worth keeping into the active MLflow run, then mark the local folder as safe to wipe."""
    kept_epochs: list[int] = epochs_to_keep(saved_epochs, best_epoch)
    for epoch in kept_epochs:
        mlflow.log_artifact(str(checkpoint_path(run_dir, epoch)))
    mlflow.set_tag("best_epoch", best_epoch)
    (run_dir / COPIED_MARKER).touch()
    get_logger().info("Checkpoints kept in MLflow: epochs %s (best: %d)", kept_epochs, best_epoch)


def wipe_old_checkpoints(runs_dir: Path, resumed_model: Path | None) -> None:
    """Delete the local folders of the previous runs, only those already copied to MLflow.
    The folder of the checkpoint this training resumed from is kept."""
    logger = get_logger()
    for marker in sorted(runs_dir.glob(f"*/{COPIED_MARKER}")):
        run_dir: Path = marker.parent
        if resumed_model is not None and resumed_model.resolve().is_relative_to(run_dir.resolve()):
            continue
        try:
            shutil.rmtree(run_dir)
            logger.info("Wiped old local checkpoints: %s", run_dir)
        except OSError as error:  # Example: a file still open in another program. Not worth stopping a training
            logger.warning("Could not wipe %s: %s", run_dir, error)

"""Keeps in logs/epoch.log what the current training does not send to MLflow: its confusion matrices and mix table."""
import re
import shutil
from datetime import datetime
from pathlib import Path

from src.logger import get_logger

LOGS_DIR: Path = Path("logs")
EPOCH_LOG: Path = LOGS_DIR / "epoch.log"

COLOR_CODES: re.Pattern[str] = re.compile(r"\033\[[0-9;]*m")


def write(text: str) -> None:
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with EPOCH_LOG.open("a", encoding="utf-8") as file:
            file.write(COLOR_CODES.sub("", text) + "\n")
    except OSError as error:  # the log is a bonus: never stop a training for it
        get_logger().warning("Could not write %s: %s", EPOCH_LOG, error)


def start_epoch_log(model_name: str, first_epoch: int, last_epoch: int) -> None:
    """Wipe the logs of the previous training, and start the file of this one."""
    try:
        if LOGS_DIR.exists():
            shutil.rmtree(LOGS_DIR)
    except OSError as error:  # Example: a file still open in another program
        get_logger().warning("Could not wipe %s: %s", LOGS_DIR, error)
    write(f"{model_name}, epochs {first_epoch} to {last_epoch}, started {datetime.now():%Y-%m-%d %H:%M:%S}")


def print_and_log(text: str) -> None:
    """Print in the terminal with its colors, and add to the file without them."""
    print(text)
    write(text)

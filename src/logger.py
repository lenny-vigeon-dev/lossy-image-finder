import os
import logging

class ColoredFormatter(logging.Formatter):
    RESET = "\033[0m"

    COLORS = {
        logging.DEBUG: "\033[36m",     # Cyan
        logging.INFO: "\033[32m",      # Green
        logging.WARNING: "\033[33m",   # Yellow
        logging.ERROR: "\033[31m",     # Red
        logging.CRITICAL: "\033[1;31m", # Bold red
    }

    def format(self, record):
        color = self.COLORS.get(record.levelno, self.RESET)
        try:
            record.relpath = os.path.relpath(record.pathname)
        except ValueError:  # Windows paths on different drives have no relative path.
            record.relpath = record.pathname
        formatter = logging.Formatter(
            fmt=f"%(asctime)s {color}[%(levelname)s]{self.RESET} "
                "%(relpath)s -> %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        return formatter.format(record)


def setup_logging(level=logging.INFO):
    handler = logging.StreamHandler()
    handler.setFormatter(ColoredFormatter())

    logging.basicConfig(
        level=level,
        handlers=[handler],
        force=True,
    )

def get_logger() -> logging.Logger:
    return logging.getLogger(__name__)

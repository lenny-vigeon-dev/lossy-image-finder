import yaml
from pathlib import Path
from .schema import Config
from src.logger import get_logger

def load_config(path: Path) -> Config:
    get_logger().info(f"Loading config at: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    return Config.model_validate(data)
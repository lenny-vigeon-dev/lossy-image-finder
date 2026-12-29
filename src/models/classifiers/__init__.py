import torch
import torch.nn as nn
from typing import Any
from pathlib import Path
import os

from src.logger import get_logger
from src.dataloaders import COMPRESSIONS
from src.train.classifier.label_format import LabelFormat

DEFAULT_CLASSES: list[str] = COMPRESSIONS + ["clean", "mix"]

class AClassifierModel(nn.Module):
    def __init__(self,
        input_resolution: tuple[int, int],
        output_classes: list[str],
        name: str = "Unnamed Classifier Model",
        description: str = "No description provided",
        label_format: LabelFormat = "SingleLabel"
    ) -> None:
        super(AClassifierModel, self).__init__()

        self.name: str = name
        self.description: str = description
        self.classes: list[str] = output_classes
        self.input_resolution: tuple[int, int] = input_resolution
        self.label_format: LabelFormat = label_format

from .classifier1 import Classifier1
from .classifier2 import Classifier2
from .classifier3v import Classifier3v
from .classifier4 import Classifier4
from .classifier4a import Classifier4a
from .classifier4b import Classifier4b
from .classifier4c import Classifier4c

CLASSIFIER_ARCHS: dict[str, Any] = {
    "classifier1": Classifier1,
    "classifier2": Classifier2,
    "classifier3v": Classifier3v,
    "classifier4": Classifier4,
    "classifier4a": Classifier4a,
    "classifier4b": Classifier4b,
    "classifier4c": Classifier4c,
}

def load_model(model_path: Path, device: torch.device) -> AClassifierModel:
    """Load a checkpoint into the first of SUPPORTED_ARCHITECTURES whose
    state_dict matches (eval mode)."""
    logger = get_logger()

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    errors = []
    for arch in CLASSIFIER_ARCHS.values():
        candidate: AClassifierModel = arch()
        try:
            candidate.load_state_dict(torch.load(model_path, map_location=device)["model"])
        except Exception as e:
            errors.append(f"{arch.__name__} : {e}")
            continue
        logger.info(f"Successfuly loaded model at: {model_path} (ARCH: {candidate.name})")
        return candidate.to(device).eval()

    error_text = "\n".join(errors)
    raise RuntimeError(
        f"No compatible architecture for {Path(model_path).name} among "
        f"{[a.__name__ for a in CLASSIFIER_ARCHS.keys()]}.\n{error_text}"
    )

def initialize_model(
    device: torch.device,
    model_arch: str | None = None,
    model_path: str | Path | None = None,
    list_model_archs: bool = False,
) -> AClassifierModel:
    """model_arch alone: a fresh model. model_path alone: the architecture is guessed from the file."""
    logger = get_logger()

    if list_model_archs:
        for arch, cls in CLASSIFIER_ARCHS.items():
            c: AClassifierModel = cls()
            print(f"=== Code Name: {arch} ===")
            print(f"\tName: {c.name}")
            print(f"\tDescription: {c.description}")
        exit(0)

    model: AClassifierModel | None = None
    if model_path is not None:
        model = load_model(model_path, device)
        if model_arch is not None:
            logger.warning(f"Loaded model arch ({model.name}) may differ from requested arch ({model_arch})")
    elif model_arch is not None:
        model = CLASSIFIER_ARCHS[model_arch]()
        model.to(device)

    if model is None:
        raise ValueError("Set --model or --model-arch")
    return model


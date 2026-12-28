import torch
import torch.nn as nn
from typing import Any
from pathlib import Path
import os

from src.logger import get_logger
from src.dataloaders import COMPRESSIONS

DEFAULT_CLASSES: list[str] = COMPRESSIONS + ["clean", "mix"]

class AClassifierModel(nn.Module):
    def __init__(self,
        input_resolution: tuple[int, int],
        output_classes: list[str],
        name: str = "Unnamed Classifier Model",
        description: str = "No description provided"
    ) -> None:
        super(AClassifierModel, self).__init__()

        self.name: str = name
        self.description: str = description
        self.classes: list[str] = output_classes
        self.input_resolution: tuple[int, int] = input_resolution

from .classifier1 import Classifier1
from .classifier2 import Classifier2
from .classifier3 import Classifier3
from .classifier3a import Classifier3a
from .classifier3b import Classifier3b
from .classifier3c import Classifier3c
from .classifier3d import Classifier3d
from .classifier3e import Classifier3e
from .classifier3f import Classifier3f
from .classifier3g import Classifier3g
from .classifier3h import Classifier3h
from .classifier3i import Classifier3i
from .classifier3j import Classifier3j
from .classifier3k import Classifier3k
from .classifier3l import Classifier3l
from .classifier3m import Classifier3m
from .classifier3n import Classifier3n
from .classifier3o import Classifier3o
from .classifier3p import Classifier3p
from .classifier3q import Classifier3q
from .classifier3r import Classifier3r
from .classifier3s import Classifier3s
from .classifier3t import Classifier3t
from .classifier3u import Classifier3u
from .classifier3v import Classifier3v
from .classifier3w import Classifier3w

CLASSIFIER_ARCHS: dict[str, Any] = {
    "classifier1": Classifier1,
    "classifier2": Classifier2,
    "classifier3": Classifier3,
    "classifier3a": Classifier3a,
    "classifier3b": Classifier3b,
    "classifier3c": Classifier3c,
    "classifier3d": Classifier3d,
    "classifier3e": Classifier3e,
    "classifier3f": Classifier3f,
    "classifier3g": Classifier3g,
    "classifier3h": Classifier3h,
    "classifier3i": Classifier3i,
    "classifier3j": Classifier3j,
    "classifier3k": Classifier3k,
    "classifier3l": Classifier3l,
    "classifier3m": Classifier3m,
    "classifier3n": Classifier3n,
    "classifier3o": Classifier3o,
    "classifier3p": Classifier3p,
    "classifier3q": Classifier3q,
    "classifier3r": Classifier3r,
    "classifier3s": Classifier3s,
    "classifier3t": Classifier3t,
    "classifier3u": Classifier3u,
    "classifier3v": Classifier3v,
    "classifier3w": Classifier3w,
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


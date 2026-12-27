import torch

from src.logger import get_logger

def get_device(requested: str | None = None) -> torch.device:
    """The requested device if it is available, else the best available one: CUDA, then ROCm, then CPU."""
    logger = get_logger()
    has_gpu: bool = torch.cuda.is_available()  # also True for an AMD card with the ROCm version of PyTorch
    is_rocm: bool = torch.version.hip is not None
    available: dict[str, bool] = {  # best first
        "cuda": has_gpu and not is_rocm,
        "rocm": has_gpu and is_rocm,
        "cpu": True,
    }

    picked: str = next(name for name, is_available in available.items() if is_available)
    if requested is not None:
        if available.get(requested, False):
            picked = requested
        else:
            logger.warning(f"Device {requested.upper()} is not available, falling back to {picked.upper()}")

    if picked == "cpu":
        logger.warning("Using device: CPU")
        return torch.device("cpu")

    logger.info(f"Using device: {picked.upper()}")
    return torch.device("cuda")  # PyTorch names ROCm devices "cuda" too
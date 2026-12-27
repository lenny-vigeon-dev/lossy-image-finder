from collections.abc import Callable

from PIL import Image

from . import av1, hevc, jpeg, webp

COMPRESSORS: dict[str, Callable[[Image.Image, int], Image.Image]] = {
    "jpeg": jpeg.compress_jpeg,
    "webp": webp.compress_webp,
    "hevc": hevc.compress_hevc,
    "av1": av1.compress_av1,
}
COMPRESSIONS: list[str] = list(COMPRESSORS)

# Largest dezoom per compression: its biggest transform block then covers a single pixel, beyond that no trace is left
MAX_DEZOOMS: dict[str, int] = {
    "jpeg": jpeg.MAX_DEZOOM,
    "webp": webp.MAX_DEZOOM,
    "hevc": hevc.MAX_DEZOOM,
    "av1": av1.MAX_DEZOOM,
}

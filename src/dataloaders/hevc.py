from io import BytesIO

import pillow_heif
from PIL import Image

pillow_heif.register_heif_opener()  # lets Pillow read and write HEIF

MAX_DEZOOM: int = 32  # HEVC transforms blocks of up to 32x32


def compress_hevc(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    # No encoder threads: the dataloader workers already use the CPU cores
    image.save(buffer, format="HEIF", quality=quality, enc_params={"x265:pools": "none", "x265:frame-threads": "1"})
    return Image.open(buffer).convert("RGB")

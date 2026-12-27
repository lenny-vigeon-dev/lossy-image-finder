from io import BytesIO

from PIL import Image

MAX_DEZOOM: int = 8  # JPEG transforms 8x8 blocks


def compress_jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return Image.open(buffer).convert("RGB")

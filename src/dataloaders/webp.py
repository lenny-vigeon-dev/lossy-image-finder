from io import BytesIO

from PIL import Image

MAX_DEZOOM: int = 4  # lossy WebP transforms 4x4 blocks


def compress_webp(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    image.save(buffer, format="WEBP", quality=quality)
    return Image.open(buffer).convert("RGB")

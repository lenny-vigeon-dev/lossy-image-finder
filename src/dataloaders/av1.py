from io import BytesIO

from PIL import Image

MAX_DEZOOM: int = 64  # AV1 transforms blocks of up to 64x64


def compress_av1(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    # One encoder thread: the dataloader workers already use the CPU cores
    image.save(buffer, format="AVIF", quality=quality, max_threads=1)
    return Image.open(buffer).convert("RGB")

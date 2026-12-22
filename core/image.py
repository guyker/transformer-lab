"""Load a local image in the format expected by standard vision checkpoints."""

from pathlib import Path

from PIL import Image, ImageOps


def load_rgb(path: str) -> Image.Image:
    with Image.open(Path(path)) as image:
        # Honor phone-camera rotation metadata before discarding it.
        return ImageOps.exif_transpose(image).convert("RGB")

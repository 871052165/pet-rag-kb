"""Small image helpers: validate file headers and build cached thumbnails."""
import hashlib
import os
from PIL import Image

from . import config


def valid_image(path, min_size=500):
    """Return True only for non-truncated JPEG/PNG files.

    Useful when downloading from rate-limited mirrors that may return an HTML/
    text error body with an image extension.
    """
    if not path or not os.path.exists(path) or os.path.getsize(path) < min_size:
        return False
    with open(path, "rb") as f:
        head = f.read(8)
    return head.startswith(b"\xff\xd8\xff") or head.startswith(b"\x89PNG\r\n\x1a\n")


def thumb(path, max_side=512):
    """Downscale an image to cap visual tokens on an 8GB GPU, cached by path hash."""
    if not valid_image(path):
        return None
    os.makedirs(config.THUMB_DIR, exist_ok=True)
    key = hashlib.md5(os.path.abspath(path).encode("utf-8")).hexdigest() + ".jpg"
    out = os.path.join(config.THUMB_DIR, key)
    if valid_image(out):
        return out
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            im.save(out, "JPEG", quality=85)
        return out
    except Exception:
        return None

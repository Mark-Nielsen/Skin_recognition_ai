"""Robust billedindlæsning.

Formatet bestemmes altid ud fra indholdet (Pillow læser magic bytes), aldrig
ud fra filendelsen – fx er `seed_555-ingame.webp` i virkeligheden en JPEG.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps

NEUTRAL_GRAY = (128, 128, 128)

ImageSource = Path | str | bytes | BinaryIO


def open_image(src: ImageSource) -> Image.Image:
    """Åbn et billede ud fra indholdet. Animerede billeder → første frame."""
    if isinstance(src, bytes):
        src = io.BytesIO(src)
    im = Image.open(src)
    if getattr(im, "n_frames", 1) > 1:
        im.seek(0)
    im.load()
    return im


def to_rgb(im: Image.Image, bg: tuple[int, int, int] = NEUTRAL_GRAY) -> Image.Image:
    """EXIF-transpose og alpha → composite på (grå) baggrund. Returnerer RGB."""
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        canvas = Image.new("RGBA", im.size, (*bg, 255))
        canvas.alpha_composite(im)
        return canvas.convert("RGB")
    return im.convert("RGB")


def limit_side(im: Image.Image, max_side: int) -> Image.Image:
    """Nedskalér (bevarer aspect ratio), hvis længste side > max_side."""
    w, h = im.size
    if max(w, h) <= max_side:
        return im
    s = max_side / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)


def load_rgb(src: ImageSource, max_side: int | None = 4096) -> np.ndarray:
    """Query-billede → uint8 HxWx3 RGB."""
    im = to_rgb(open_image(src))
    if max_side:
        im = limit_side(im, max_side)
    return np.asarray(im, dtype=np.uint8)


def load_rgba(src: ImageSource) -> np.ndarray:
    """Referencebillede → uint8 HxWx4 RGBA (alpha bevares uændret)."""
    return np.asarray(open_image(src).convert("RGBA"), dtype=np.uint8)

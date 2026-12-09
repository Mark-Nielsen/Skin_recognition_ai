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


def expand_box(box: tuple[float, float, float, float], frac: float, W: int, H: int) -> tuple[int, int, int, int]:
    """Udvid (x0, y0, x1, y1) med `frac` af bredde/højde på hver side og klip til billedet."""
    x0, y0, x1, y1 = box
    dx, dy = frac * (x1 - x0), frac * (y1 - y0)
    return (max(0, int(np.floor(x0 - dx))), max(0, int(np.floor(y0 - dy))),
            min(W, int(np.ceil(x1 + dx))), min(H, int(np.ceil(y1 + dy))))


def letterbox(img: np.ndarray, size: int, fill: tuple[int, int, int] = NEUTRAL_GRAY) -> np.ndarray:
    """Skalér (bevar aspect ratio) så længste side = size, og fyld op til size×size med grå.

    Samme funktion bruges i den syntetiske generator og ved inferens.
    """
    import cv2

    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.empty((size, size, 3), np.uint8)
    out[:] = fill
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def atomic_write_text(path: Path, text: str) -> None:
    """Skriv tekst via en midlertidig fil + os.replace, så et nedbrud aldrig efterlader en halv fil."""
    import os
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(obj, path: Path) -> None:
    """torch.save via en midlertidig fil + os.replace (se atomic_write_text)."""
    import os

    import torch
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

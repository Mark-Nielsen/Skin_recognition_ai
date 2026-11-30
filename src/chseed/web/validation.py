"""Fase 7 – validering af uploads.

Krav (alle skal opfyldes):
- Endelse (case-insensitive) ∈ {.jpg, .jpeg, .png} OG indhold verificeret af Pillow som JPEG/PNG.
  Endelse og indhold behøver ikke matche hinanden (en PNG ved navn .jpg er OK).
- Maks størrelse (afvises allerede under streaming i app.py), maks megapixel
  (Image.MAX_IMAGE_PIXELS sættes eksplicit), korteste side ≥ min_side. Ingen andre krav.
- Animeret PNG: kun første frame.
"""
from __future__ import annotations

import io
import warnings
from pathlib import PurePath

import numpy as np
from PIL import Image

from chseed.config import WebCfg
from chseed.io import limit_side, to_rgb

ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}


class UploadError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def check_extension(filename: str | None) -> None:
    ext = PurePath(filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise UploadError(415, "Filtypen er ikke tilladt. Upload et billede i formatet .jpg, .jpeg eller .png.")


def check_size(n_bytes: int, web: WebCfg) -> None:
    if n_bytes > web.max_upload_mb * 1024 * 1024:
        raise UploadError(413, f"Filen er for stor. Den maksimale størrelse er {web.max_upload_mb:g} MB.")
    if n_bytes == 0:
        raise UploadError(400, "Filen er tom.")


def decode_image(data: bytes, web: WebCfg) -> np.ndarray:
    """Verificér indhold og returnér RGB (uint8 H×W×3). Kaster UploadError med dansk besked."""
    max_px = int(web.max_megapixels * 1_000_000)
    Image.MAX_IMAGE_PIXELS = max_px
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(data))
            fmt = im.format
            if fmt not in ALLOWED_FORMATS:
                raise UploadError(415, "Filens indhold er ikke et JPEG- eller PNG-billede.")
            w, h = im.size
            if w * h > max_px:
                raise UploadError(413, f"Billedet har for mange pixels. Grænsen er {web.max_megapixels:g} megapixel.")
            if min(w, h) < web.min_side:
                raise UploadError(400, f"Billedet er for lille. Korteste side skal være mindst {web.min_side} pixels.")
            if getattr(im, "n_frames", 1) > 1:  # animeret PNG → første frame
                im.seek(0)
            im.load()
    except UploadError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise UploadError(413, f"Billedet har for mange pixels. Grænsen er {web.max_megapixels:g} megapixel.")
    except Exception:
        raise UploadError(415, "Filen kunne ikke læses som et JPEG- eller PNG-billede.")
    return np.asarray(limit_side(to_rgb(im), 4096), dtype=np.uint8)

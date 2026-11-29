import io

import numpy as np
from PIL import Image

from chseed.io import NEUTRAL_GRAY, load_rgb, load_rgba


def _encode(im: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kw)
    return buf.getvalue()


def test_format_from_content_not_extension(tmp_path):
    # Som seed_555-ingame: JPEG-indhold med .webp-endelse
    p = tmp_path / "seed_555-ingame.webp"
    p.write_bytes(_encode(Image.new("RGB", (64, 48), (200, 30, 30)), "JPEG"))
    a = load_rgb(p)
    assert a.shape == (48, 64, 3) and a.dtype == np.uint8
    assert abs(int(a[..., 0].mean()) - 200) < 10


def test_exif_rotation():
    im = Image.new("RGB", (80, 40), (0, 0, 255))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: roter 90° CW ved visning
    a = load_rgb(_encode(im, "JPEG", exif=exif.tobytes()))
    assert a.shape[:2] == (80, 40)


def test_rgba_composited_on_gray():
    im = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
    im.putpixel((0, 0), (255, 0, 0, 255))
    a = load_rgb(_encode(im, "PNG"))
    assert a.shape == (10, 10, 3)
    assert tuple(a[5, 5]) == NEUTRAL_GRAY
    assert tuple(a[0, 0]) == (255, 0, 0)


def test_animated_png_first_frame():
    frames = [Image.new("RGB", (16, 16), c) for c in ((10, 200, 10), (200, 10, 10))]
    buf = io.BytesIO()
    frames[0].save(buf, format="PNG", save_all=True, append_images=frames[1:])
    a = load_rgb(buf.getvalue())
    assert tuple(a[0, 0]) == (10, 200, 10)


def test_large_image_downscaled():
    a = load_rgb(_encode(Image.new("RGB", (5000, 100)), "PNG"), max_side=4096)
    assert max(a.shape[:2]) == 4096


def test_load_rgba_keeps_alpha():
    im = Image.new("RGBA", (4, 4), (1, 2, 3, 40))
    assert load_rgba(_encode(im, "WEBP", lossless=True))[0, 0, 3] == 40

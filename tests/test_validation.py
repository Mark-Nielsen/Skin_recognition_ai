import io

import numpy as np
import pytest
from PIL import Image

from chseed.config import load_config
from chseed.web.validation import UploadError, check_extension, check_size, decode_image

WEB = load_config("configs/default.yaml").web


def enc(fmt: str, size=(100, 80), mode="RGB", **kw) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, (120, 60, 200) if mode == "RGB" else None).save(buf, format=fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("size", [(1024, 576), (1439, 1439), (3840, 2160), (300, 1200), (64, 64)])
@pytest.mark.parametrize("fmt,ext", [("JPEG", ".jpg"), ("PNG", ".png"), ("JPEG", ".jpeg")])
def test_accepts_any_size_and_aspect(size, fmt, ext):
    check_extension(f"screenshot{ext.upper()}")
    rgb = decode_image(enc(fmt, size), WEB)
    assert rgb.shape == (size[1], size[0], 3)


def test_png_named_jpg_is_ok():
    check_extension("billede.jpg")
    assert decode_image(enc("PNG"), WEB).shape[2] == 3


@pytest.mark.parametrize("name", ["a.webp", "a.gif", "a.bmp", "a", "a.jpg.exe"])
def test_rejects_bad_extensions(name):
    with pytest.raises(UploadError) as e:
        check_extension(name)
    assert e.value.status == 415


def test_rejects_webp_content_renamed_png():
    check_extension("x.png")
    with pytest.raises(UploadError) as e:
        decode_image(enc("WEBP"), WEB)
    assert e.value.status == 415


def test_rejects_gif_content():
    with pytest.raises(UploadError) as e:
        decode_image(enc("GIF", mode="P"), WEB)
    assert e.value.status == 415


def test_rejects_text_renamed_jpg():
    check_extension("x.jpg")
    with pytest.raises(UploadError) as e:
        decode_image(b"dette er ikke et billede", WEB)
    assert e.value.status == 415


def test_rejects_too_large_file():
    with pytest.raises(UploadError) as e:
        check_size(int(15.5 * 1024 * 1024), WEB)
    assert e.value.status == 413


def test_rejects_decompression_bomb():
    # 8000×7000 = 56 MP > 50 MP: lille PNG-fil, men for mange pixels
    data = enc("PNG", (8000, 7000), mode="L")
    with pytest.raises(UploadError) as e:
        decode_image(data, WEB)
    assert e.value.status == 413


def test_rejects_short_side_below_64():
    with pytest.raises(UploadError) as e:
        decode_image(enc("PNG", (500, 63)), WEB)
    assert e.value.status == 400


def test_animated_png_first_frame():
    frames = [Image.new("RGB", (80, 80), c) for c in ((10, 200, 10), (200, 10, 10))]
    buf = io.BytesIO()
    frames[0].save(buf, format="PNG", save_all=True, append_images=frames[1:])
    rgb = decode_image(buf.getvalue(), WEB)
    assert tuple(rgb[0, 0]) == (10, 200, 10)


def test_messages_are_english():
    with pytest.raises(UploadError) as e:
        check_extension("a.gif")
    assert "not allowed" in e.value.message
    assert isinstance(np.zeros(1), np.ndarray)

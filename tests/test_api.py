"""API-tests med en dummy-model (5 seeds) – ingen GPU eller checkpoint nødvendig."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from chseed.config import load_config
from chseed.retrieval.predict import combine, softmax

SEEDS = [3, 17, 555, 661, 999]


class DummyPredictor:
    ckpt_hash = "dummy0123456789"
    device = "cpu"

    def __init__(self):
        self.calls = []

    def predict(self, rgb, crop=None):
        self.calls.append((rgb.shape, crop))
        logits = np.array([1.0, 2.0, 5.0, 4.0, 0.5])
        p = softmax(combine(logits, None, 0.0))
        order = np.argsort(-p)
        h, w = rgb.shape[:2]
        box = crop or (0, 0, w, h)
        return {
            "results": [{"rank": r + 1, "seed": SEEDS[j], "probability": float(p[j]), "matched_view": None,
                         "score": 0.0, "inliers": None,
                         "reference_urls": {v: f"/api/reference/{v}/{SEEDS[j]}" for v in ("front", "back", "top")}}
                        for r, j in enumerate(order[:3])],
            "crop_used": dict(zip("xywh", box)), "auto_crop": False, "low_confidence": False,
            "timing_ms": {"detect": 0, "classify": 1, "rerank": 0, "total": 1},
        }


@pytest.fixture()
def client():
    from chseed.web.app import create_app
    cfg = load_config("configs/default.yaml")
    cfg.web.rate_limit_per_min = 0
    dummy = DummyPredictor()
    with TestClient(create_app(cfg, predictor_factory=lambda: dummy)) as c:
        c.dummy = dummy
        yield c


def img_bytes(fmt="JPEG", size=(320, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 90, 200)).save(buf, format=fmt)
    return buf.getvalue()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "dummy0123456789", "device": "cpu"}


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "seed-finder" in r.text


def test_predict_schema(client):
    r = client.post("/api/predict", files={"file": ("shot.jpg", img_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d) == {"results", "crop_used", "auto_crop", "low_confidence", "timing_ms"}
    assert [x["rank"] for x in d["results"]] == [1, 2, 3]
    probs = [x["probability"] for x in d["results"]]
    assert probs == sorted(probs, reverse=True)
    for x in d["results"]:
        assert set(x) == {"rank", "seed", "probability", "matched_view", "score", "inliers", "reference_urls"}
        assert set(x["reference_urls"]) == {"front", "back", "top"}
    assert set(d["crop_used"]) == {"x", "y", "w", "h"}
    assert set(d["timing_ms"]) == {"detect", "classify", "rerank", "total"}


def test_predict_with_crop_overrides(client):
    r = client.post("/api/predict", files={"file": ("shot.png", img_bytes("PNG"), "image/png")},
                    data={"crop": json.dumps({"x": 10, "y": 20, "w": 100, "h": 50})})
    assert r.status_code == 200
    assert client.dummy.calls[-1][1] == (10, 20, 100, 50)


@pytest.mark.parametrize("name,data,status", [
    ("a.webp", None, 415),
    ("a.gif", None, 415),
    ("a.png", b"ikke et billede", 415),
])
def test_predict_errors(client, name, data, status):
    r = client.post("/api/predict", files={"file": (name, data or img_bytes(), "application/octet-stream")})
    assert r.status_code == status
    assert "error" in r.json()


def test_predict_webp_content_named_png(client):
    buf = io.BytesIO()
    Image.new("RGB", (200, 200)).save(buf, format="WEBP")
    r = client.post("/api/predict", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code == 415


def test_predict_too_small(client):
    r = client.post("/api/predict", files={"file": ("x.png", img_bytes("PNG", (500, 40)), "image/png")})
    assert r.status_code == 400


def test_predict_too_large_rejected(client):
    big = b"\xff\xd8" + b"0" * (16 * 1024 * 1024)
    r = client.post("/api/predict", files={"file": ("x.jpg", big, "image/jpeg")})
    assert r.status_code == 413
    assert "MB" in r.json()["error"]


def test_predict_missing_file(client):
    r = client.post("/api/predict", data={"crop": "{}"})
    assert r.status_code == 400


def test_bad_crop(client):
    r = client.post("/api/predict", files={"file": ("a.jpg", img_bytes(), "image/jpeg")}, data={"crop": "nej"})
    assert r.status_code == 400


def test_reference_unknown_view(client):
    assert client.get("/api/reference/side/1").status_code == 404


def test_rate_limit():
    from chseed.web.app import create_app
    cfg = load_config("configs/default.yaml")
    cfg.web.rate_limit_per_min = 2
    with TestClient(create_app(cfg, predictor_factory=DummyPredictor)) as c:
        codes = [c.post("/api/predict", files={"file": ("a.jpg", img_bytes(), "image/jpeg")}).status_code
                 for _ in range(3)]
    assert codes == [200, 200, 429]

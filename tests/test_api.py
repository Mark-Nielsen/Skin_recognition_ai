"""API-tests med en dummy-predictor (router + 2 specialister à 5 seeds, 1 skin uden specialist)
– ingen GPU eller checkpoint nødvendig."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from chseed.config import load_config
from chseed.retrieval.predict import combine, softmax

SEEDS = [3, 17, 555, 661, 999]


ITEMS = [{"id": "ak-47", "name": "AK-47 | Case Hardened", "kind": "rifle", "views": ["front", "back", "top"],
          "available": True},
         {"id": "karambit", "name": "★ Karambit | Case Hardened", "kind": "knife", "views": ["front", "back"],
          "available": True},
         {"id": "nomad-knife", "name": "★ Nomad Knife | Case Hardened", "kind": "knife", "views": ["front", "back"],
          "available": False}]


class DummyPredictor:
    ckpt_hash = "dummy0123456789"
    device = "cpu"
    items = ITEMS
    n_specialists = 2

    def __init__(self):
        self.calls = []

    def predict(self, rgb, crop=None, item=None):
        self.calls.append((rgb.shape, crop, item))
        it = next(i for i in ITEMS if i["id"] == (item or "karambit"))
        logits = np.array([1.0, 2.0, 5.0, 4.0, 0.5])
        p = softmax(combine(logits, None, 0.0))
        order = np.argsort(-p)
        h, w = rgb.shape[:2]
        box = crop or (0, 0, w, h)
        info = {"id": it["id"], "name": it["name"], "probability": None if item else 0.9}
        return {
            "item": info, "item_forced": item is not None, "item_candidates": [] if item else [info],
            "specialist": it["id"], "specialist_available": True,
            "results": [{"rank": r + 1, "seed": SEEDS[j], "probability": float(p[j]), "matched_view": None,
                         "score": 0.0, "inliers": None,
                         "reference_urls": {v: f"/api/reference/{it['id']}/{v}/{SEEDS[j]}" for v in it["views"]}}
                        for r, j in enumerate(order[:3])],
            "crop_used": dict(zip("xywh", box)), "auto_crop": False, "low_confidence": False,
            "timing_ms": {"detect": 0, "route": 1, "classify": 1, "total": 2},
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
    assert r.json() == {"status": "ok", "model": "dummy0123456789", "specialists": 2, "device": "cpu"}


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Pattern Finder" in r.text and 'lang="en"' in r.text


def test_items(client):
    r = client.get("/api/items")
    assert r.status_code == 200 and [i["id"] for i in r.json()] == ["ak-47", "karambit", "nomad-knife"]
    assert [i["available"] for i in r.json()] == [True, True, False]


def test_predict_schema(client):
    r = client.post("/api/predict", files={"file": ("shot.jpg", img_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d) == {"item", "item_forced", "item_candidates", "specialist", "specialist_available", "results",
                      "crop_used", "auto_crop", "low_confidence", "timing_ms"}
    assert set(d["item"]) == {"id", "name", "probability"} and d["item_forced"] is False
    assert [x["rank"] for x in d["results"]] == [1, 2, 3]
    probs = [x["probability"] for x in d["results"]]
    assert probs == sorted(probs, reverse=True)
    for x in d["results"]:
        assert set(x) == {"rank", "seed", "probability", "matched_view", "score", "inliers", "reference_urls"}
        assert set(x["reference_urls"]) == {"front", "back"}  # kniv: ingen Top-reference
    assert set(d["crop_used"]) == {"x", "y", "w", "h"}
    assert set(d["timing_ms"]) == {"detect", "route", "classify", "total"}


def test_predict_with_crop_overrides(client):
    r = client.post("/api/predict", files={"file": ("shot.png", img_bytes("PNG"), "image/png")},
                    data={"crop": json.dumps({"x": 10, "y": 20, "w": 100, "h": 50})})
    assert r.status_code == 200
    assert client.dummy.calls[-1][1] == (10, 20, 100, 50)


def test_predict_forced_item(client):
    r = client.post("/api/predict", files={"file": ("shot.jpg", img_bytes(), "image/jpeg")}, data={"item": "ak-47"})
    assert r.status_code == 200
    d = r.json()
    assert d["item"]["id"] == "ak-47" and d["item_forced"] is True and d["specialist"] == "ak-47"
    assert d["item_candidates"] == []  # routeren springes over
    assert set(d["results"][0]["reference_urls"]) == {"front", "back", "top"}
    assert client.dummy.calls[-1][2] == "ak-47"


def test_predict_item_without_specialist(client):
    n = len(client.dummy.calls)
    r = client.post("/api/predict", files={"file": ("shot.jpg", img_bytes(), "image/jpeg")},
                    data={"item": "nomad-knife"})
    assert r.status_code == 400 and "no specialist" in r.json()["error"]
    assert len(client.dummy.calls) == n  # afvist før modellen kaldes


def test_predict_unknown_item(client):
    r = client.post("/api/predict", files={"file": ("shot.jpg", img_bytes(), "image/jpeg")}, data={"item": "m9"})
    assert r.status_code == 400 and "skin" in r.json()["error"]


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
    assert client.get("/api/reference/ak-47/side/1").status_code == 404
    assert client.get("/api/reference/m9/front/1").status_code == 404


def test_rate_limit():
    from chseed.web.app import create_app
    cfg = load_config("configs/default.yaml")
    cfg.web.rate_limit_per_min = 2
    with TestClient(create_app(cfg, predictor_factory=DummyPredictor)) as c:
        codes = [c.post("/api/predict", files={"file": ("a.jpg", img_bytes(), "image/jpeg")}).status_code
                 for _ in range(3)]
    assert codes == [200, 200, 429]

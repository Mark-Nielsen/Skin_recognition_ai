import copy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from chseed.config import REPO_ROOT, Config, load_config
from chseed.data.augment import photometric
from chseed.io import letterbox

cfg = load_config("configs/default.yaml")
HAVE_REFS = all((cfg.artifacts / "refs" / i.id / "meta.json").exists() for i in cfg.items.items)
needs_refs = pytest.mark.skipif(not HAVE_REFS, reason="kør chseed-audit + chseed-preprocess først")


@pytest.fixture(scope="module")
def gen():
    from chseed.data.dataset import SyntheticGenerator
    return SyntheticGenerator(cfg)


@needs_refs
@pytest.mark.parametrize("item", ["ak-47", "five-seven", "karambit", "hydra-gloves", "huntsman-knife"])
@pytest.mark.parametrize("mode", ["first_person", "inspect", "part_crop"])
def test_output_shape_all_modes(gen, item, mode):
    rng = np.random.default_rng(1)
    for seed in (0, 661, 948):  # huntsman 948 mangler Top-view
        img, meta = gen.sample(item, seed, rng, mode)
        assert img.shape == (cfg.model.input_size, cfg.model.input_size, 3) and img.dtype == np.uint8
        assert meta["mode"] == mode


@needs_refs
def test_catalog_classes():
    from chseed.data.dataset import catalog_classes
    cl = catalog_classes(cfg)
    assert len(cl) == 22 * 1001 and cl[0] == ("ak-47", 0) and len(set(cl)) == len(cl)


def test_hue_above_15_rejected_by_config():
    raw = yaml.safe_load((REPO_ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    raw = copy.deepcopy(raw)
    raw["augment"]["color"]["hue_max_deg"] = 16
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_hue_above_15_rejected_by_photometric():
    bad = SimpleNamespace(hue_max_deg=30, saturation=(1, 1), contrast=(1, 1), gamma=(1, 1))
    with pytest.raises(AssertionError):
        photometric(np.zeros((8, 8, 3), np.float32), np.random.default_rng(0), bad)


def _weighted_circ_mean(h_deg, w):
    a = np.deg2rad(h_deg)
    return np.rad2deg(np.arctan2((np.sin(a) * w).sum(), (np.cos(a) * w).sum())) % 360


def _circ_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


@needs_refs
def test_color_invariance_blue_gold_separation():
    """Blå- og guld-klynger inden for masken bevarer deres indbyrdes hue-afstand (< 20° ændring)."""
    from chseed.data.refs import RefBank
    bank = RefBank(cfg.artifacts / "refs" / "ak-47")
    rgba = bank.rgba("front", 661).astype(np.float32)
    info = bank.masks("front")[1]
    rgb = rgba[..., :3]

    def clusters(img):
        hsv = cv2.cvtColor((img / 255).astype(np.float32), cv2.COLOR_RGB2HSV)
        return hsv[..., 0][info], hsv[..., 1][info]

    h0, s0 = clusters(rgb)
    blue = (h0 > 180) & (h0 < 260) & (s0 > 0.15)
    gold = (h0 > 20) & (h0 < 70) & (s0 > 0.15)
    assert blue.sum() > 1000 and gold.sum() > 1000
    base = _circ_diff(_weighted_circ_mean(h0[blue], s0[blue]), _weighted_circ_mean(h0[gold], s0[gold]))
    rng = np.random.default_rng(0)
    for _ in range(100):
        out = photometric(rgb.copy(), rng, cfg.augment.color)
        h, s = clusters(out)
        d = _circ_diff(_weighted_circ_mean(h[blue], s[blue] + 1e-6), _weighted_circ_mean(h[gold], s[gold] + 1e-6))
        assert abs(d - base) < 20, f"hue-afstand ændret {base:.1f}° → {d:.1f}°"


def test_letterbox_shape_and_aspect():
    img = np.full((100, 300, 3), 255, np.uint8)
    out = letterbox(img, 448)
    assert out.shape == (448, 448, 3)
    rows = np.nonzero((out == 255).all(-1).any(1))[0]
    assert 145 <= len(rows) <= 151  # 448/3 ≈ 149 rækker indhold

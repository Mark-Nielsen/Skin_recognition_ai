import numpy as np
import pytest

from chseed.config import load_config
from chseed.data.parts import load_parts
from chseed.data.refs import list_seeds
from chseed.io import load_rgba

cfg = load_config("configs/default.yaml")
VIEWS, GEOMETRY = load_parts(cfg.resolve(cfg.data.parts))
ROOT = cfg.resolve(cfg.data.root) / "AK-47_Case_Hardened"


def test_required_parts_present():
    for v in ("back", "front"):
        names = set(VIEWS[v].parts)
        assert {"receiver_side", "handguard_side", "barrel_side", "magazine", "stattrak_zone"} <= names
        assert not VIEWS[v].parts["stock"].informative and not VIEWS[v].parts["grip"].informative
        assert not VIEWS[v].parts["handguard_wood"].informative
    assert {"receiver_top", "handguard_top", "barrel_top"} <= set(VIEWS["top"].parts)


def test_geometry_section():
    t = GEOMETRY["top"]
    assert {t["back_edge"], t["front_edge"]} == {"upper", "lower"}
    assert GEOMETRY["first_person_side"] in ("front", "back")


@pytest.mark.parametrize("view", ["front", "back", "top"])
def test_polygons_inside_view_and_on_mask(view):
    if not ROOT.exists():
        pytest.skip("Learning data mangler")
    vp = VIEWS[view]
    w, h = vp.size
    rgba = load_rgba(list_seeds(ROOT, view)[0][0])
    assert rgba.shape[:2] == (h, w)
    fg = rgba[..., 3] > cfg.audit.mask_alpha_threshold
    for part in vp.parts.values():
        for poly in part.polygons:
            assert poly[:, 0].min() >= 0 and poly[:, 0].max() < w, part.name
            assert poly[:, 1].min() >= 0 and poly[:, 1].max() < h, part.name
        m = part.mask(vp.size)
        overlap = (m & fg).sum() / m.sum()
        assert overlap >= 0.90, f"{view}/{part.name}: kun {overlap:.2%} på masken"

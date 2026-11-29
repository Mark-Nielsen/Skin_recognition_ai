import numpy as np
import pytest

from chseed.config import load_config
from chseed.data.fp_render import NEAR, Camera, GunModel, is_front_facing, look_rotation, render_gun, sample_camera
from chseed.data.parts import load_parts

cfg = load_config("configs/default.yaml")
REFS = cfg.artifacts / "refs"
pytestmark = pytest.mark.skipif(not (REFS / "meta.json").exists(), reason="kør chseed-preprocess først")


@pytest.fixture(scope="module")
def setup():
    from chseed.data.refs import RefBank
    bank = RefBank(REFS)
    vp, geo = load_parts(cfg.resolve(cfg.data.parts))
    model = GunModel(vp, geo, {v: bank.masks(v)[0] for v in ("front", "back", "top")})
    tex = {v: bank.rgba(v, 661) for v in ("front", "back", "top")}
    return model, tex


def test_faces_clipped_inside_screen_and_no_backfaces(setup):
    model, tex = setup
    rng = np.random.default_rng(0)
    n_rendered = 0
    for i in range(40):
        size = (int(rng.integers(720, 1601)), int(rng.integers(500, 1200)))
        side = "back" if i % 5 == 0 else "front"
        cam = sample_camera(model, cfg.augment.first_person, rng, size, side=side)
        faces, layer = render_gun(model, tex, cam)
        assert layer.shape == (size[1], size[0], 4)
        for r in faces:
            n_rendered += 1
            assert is_front_facing(r.face, cam), "bagflade blev renderet"
            hidden = "back" if side == "front" else "front"
            assert r.face.kind != hidden, "den skjulte side blev renderet"
            x0, y0, x1, y1 = r.roi
            assert 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]
            assert r.rgba.shape[:2] == (y1 - y0, x1 - x0)
            # Hjørnerne efter near-klipning ligger foran kameraet
            corners = np.array([[r.face.u0, r.face.v0], [r.face.u1, r.face.v0],
                                [r.face.u1, r.face.v1], [r.face.u0, r.face.v1]])
            world = r.face.O + corners[:, :1] * r.face.eU + corners[:, 1:] * r.face.eV
            from chseed.data.fp_render import clip_near
            assert (clip_near(cam.to_cam(world))[:, 2] >= NEAR - 1e-6).all()
    assert n_rendered > 40


def test_side_view_shows_only_front_face(setup):
    model, tex = setup
    W, H = 1400, 500
    f = 20000.0
    cam = Camera(look_rotation(np.array([0, -1.0, 0]), 0), np.array([-500, f, -150]),
                 np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]), (W, H))
    faces, layer = render_gun(model, tex, cam)
    assert faces and {r.face.kind for r in faces} == {"front"}
    assert (layer[..., 3] > 0.5).sum() > 0.1 * W * H * 0.2

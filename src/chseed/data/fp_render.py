"""Fase 2A – pseudo-3D first-person-composites.

Våbnet modelleres som kasser (segmenter: løb, handguard, receiver). Hver kasse har
  - en top-flade med tekstur fra Top-referencen,
  - en venstre side (+Y) med tekstur fra Front-referencen,
  - en højre side (−Y) med tekstur fra Back-referencen.
Alle koordinater er i "Front-pixels". Verdensaksen: X fremad (mod mundingen),
Y mod våbnets venstre side, Z op. Front-billedet: X = −fx, Z = −fy.

Hver flade projiceres med en eksakt plan-homografi H = K·[R·eU, R·eV, R·O + t]·A
(gyldig for alle punkter foran kameraet). Fladen nærklippes mod kameraets
near-plane, så kun den synlige del tegnes. Bagflader culles, og fladerne tegnes
efter dybde (painter's algorithm).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

NEAR = 4.0  # near-plane i Front-pixels


@dataclass
class Segment:
    name: str
    fx0: float       # Front-x mod mundingen (fx0 < fx1)
    fx1: float
    fy_top: float    # top-flades højde (Front-y)
    fy_bot: float    # sidefladens underkant (Front-y); magasin/greb hører ikke med
    half_w: float    # halv bredde (Front-pixels)
    ty_c: float      # Top-strimlens midterlinje (Top-y) i segmentet


@dataclass
class Face:
    segment: str
    kind: str              # "top" | "front" | "back"
    view: str              # hvilken reference teksturen kommer fra
    O: np.ndarray          # verdenspunkt for tekstur-pixel (0, 0)
    eU: np.ndarray         # verdensvektor pr. tekstur-pixel i u (x)
    eV: np.ndarray         # verdensvektor pr. tekstur-pixel i v (y)
    normal: np.ndarray     # udadvendt normal (verden)
    u0: float              # tekstur-udsnit i u (kolonner)
    u1: float
    v0: float
    v1: float


class GunModel:
    """Kasse-model bygget ud fra masker + geometri (Top ↔ Front/Back, se parts.yaml).

    `GunModel(...)` bruger de håndlavede AK-47-dele (løb/handguard/receiver; kolben er bag
    kameraet). `GunModel.auto(...)` deler blot forgrunden i lige lange segmenter – til skins
    uden del-annotering (Five-SeveN, MAC-10).
    """

    def __init__(self, views_parts: dict, geometry: dict, fg: dict[str, np.ndarray]):
        fp = views_parts["front"].parts
        size = views_parts["front"].size
        body = {"barrel": fp["barrel_side"].mask(size),
                "handguard": fp["handguard_side"].mask(size) | fp["handguard_wood"].mask(size),
                "receiver": fp["receiver_side"].mask(size)}
        cut_bh = fp["barrel_side"].bbox()[2]
        cut_hr = 0.5 * (fp["receiver_side"].bbox()[0] + fp["handguard_wood"].bbox()[2])
        cut_rs = fp["stock"].bbox()[0]
        self._build(geometry, fg, [("barrel", 0, cut_bh, body["barrel"]), ("handguard", cut_bh, cut_hr, body["handguard"]),
                                   ("receiver", cut_hr, cut_rs, body["receiver"])])

    @classmethod
    def auto(cls, geometry: dict, fg: dict[str, np.ndarray], n_segments: int = 3) -> "GunModel":
        self = cls.__new__(cls)
        cols = np.nonzero(fg["front"].any(0))[0]
        cuts = np.linspace(cols.min(), cols.max() + 1, n_segments + 1)
        names = ["muzzle", "middle", "rear"] if n_segments == 3 else [f"seg{i}" for i in range(n_segments)]
        self._build(geometry, fg, [(n, cuts[i], cuts[i + 1], fg["front"]) for i, n in enumerate(names)])
        return self

    def _build(self, geometry: dict, fg: dict[str, np.ndarray], segs: list) -> None:
        g_top = geometry["top"]["front"]
        self.a_t, self.b_t = g_top["x_slope"], g_top["x_offset"]          # fx = a_t·tx + b_t (a_t < 0: spejlet)
        bf = geometry["back_to_front"]
        self.a_b, self.b_b = bf["x_slope"], bf["x_offset"]                # fx = a_b·bx + b_b
        # Front (+Y) støder op til Top-strimlens nederste kant → +ty peger mod +Y
        self.s_y = 1.0 if geometry["top"]["front_edge"] == "lower" else -1.0
        f_fg, t_fg = fg["front"], fg["top"]
        self.segments = [self._segment(n, x0, x1, f_fg, t_fg, body) for n, x0, x1, body in segs]
        self.length = float(f_fg.shape[1])
        self.front_h = f_fg.shape[0]
        self.top_h = t_fg.shape[0]
        self.back_w = fg["back"].shape[1]
        self.back_h = fg["back"].shape[0]

    def _tx_range(self, fx0: float, fx1: float) -> tuple[float, float]:
        a, b = (fx0 - self.b_t) / self.a_t, (fx1 - self.b_t) / self.a_t
        return (a, b) if a <= b else (b, a)

    def _segment(self, name: str, fx0: float, fx1: float, f_fg: np.ndarray, t_fg: np.ndarray,
                 body: np.ndarray) -> Segment:
        cols = f_fg[:, int(fx0):int(fx1)]
        first = np.array([np.argmax(c) for c in cols.T if c.any()])
        fy_top = float(np.median(first))
        bcols = body[:, int(fx0):int(fx1)]
        last = np.array([len(c) - 1 - np.argmax(c[::-1]) for c in bcols.T if c.any()])
        fy_bot = float(np.percentile(last, 75)) + 3
        tx0, tx1 = self._tx_range(fx0, fx1)
        tcols = t_fg[:, max(0, int(tx0)):max(0, int(tx1))]
        ext = [(np.argmax(c), len(c) - 1 - np.argmax(c[::-1])) for c in tcols.T if c.any()]
        if not ext:  # Top dækker ikke segmentet (fx løbsmunding uden for Top-billedet)
            ext = [(np.argmax(c), len(c) - 1 - np.argmax(c[::-1])) for c in t_fg.T if c.any()]
        lo, hi = np.median([e[0] for e in ext]), np.median([e[1] for e in ext])
        return Segment(name, fx0, fx1, fy_top, fy_bot, 0.5 * (hi - lo) * abs(self.a_t), 0.5 * (lo + hi))

    @property
    def rear(self) -> Segment:
        """Bagerste segment (kameraet sidder bag og over det)."""
        return self.segments[-1]

    @property
    def grip(self) -> Segment:
        """Segmentet, støttehånden holder om (AK: handguard)."""
        return self.segments[len(self.segments) // 2]

    def faces(self) -> list[Face]:
        out = []
        for s in self.segments:
            z_top = -s.fy_top
            # Top: tekstur (tx, ty) → X = −(a_t·tx + b_t), Y = s_y·(ty − ty_c)·|a_t|, Z = z_top
            tx0, tx1 = self._tx_range(s.fx0, s.fx1)
            at = abs(self.a_t)
            tw = s.half_w / at + 2  # kun kassens bredde (uden ladehåndtag o.l.)
            out.append(Face(s.name, "top", "top",
                            O=np.array([-self.b_t, -self.s_y * s.ty_c * at, z_top]),
                            eU=np.array([-self.a_t, 0, 0]), eV=np.array([0, self.s_y * at, 0]),
                            normal=np.array([0, 0, 1.0]), u0=tx0, u1=tx1, v0=s.ty_c - tw, v1=s.ty_c + tw))
            # Front (venstre side, +Y): (fx, fy) → X = −fx, Y = +half_w, Z = −fy
            out.append(Face(s.name, "front", "front",
                            O=np.array([0, s.half_w, 0.0]), eU=np.array([-1.0, 0, 0]), eV=np.array([0, 0, -1.0]),
                            normal=np.array([0, 1.0, 0]), u0=s.fx0, u1=s.fx1, v0=0, v1=s.fy_bot))
            # Back (højre side, −Y): (bx, by) → X = −(a_b·bx + b_b), Y = −half_w, Z = −by
            bx0, bx1 = sorted(((s.fx0 - self.b_b) / self.a_b, (s.fx1 - self.b_b) / self.a_b))
            out.append(Face(s.name, "back", "back",
                            O=np.array([-self.b_b, -s.half_w, 0.0]), eU=np.array([-self.a_b, 0, 0]),
                            eV=np.array([0, 0, -1.0]), normal=np.array([0, -1.0, 0]),
                            u0=bx0, u1=bx1, v0=0, v1=s.fy_bot))
        return out

    def segment(self, name: str) -> Segment:
        return next(s for s in self.segments if s.name == name)


@dataclass
class Camera:
    R: np.ndarray        # verden → kamera (rækker: højre, ned, frem)
    C: np.ndarray        # kameraets position (verden)
    K: np.ndarray        # intrinsics
    size: tuple[int, int]  # (W, H)

    def to_cam(self, P: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(P) - self.C) @ self.R.T

    def project(self, Pc: np.ndarray) -> np.ndarray:
        p = Pc @ self.K.T
        return p[:, :2] / p[:, 2:3]


def look_rotation(fwd: np.ndarray, roll_deg: float) -> np.ndarray:
    f = fwd / np.linalg.norm(fwd)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    a = np.deg2rad(roll_deg)
    r, d = np.cos(a) * r + np.sin(a) * d, -np.sin(a) * r + np.cos(a) * d
    return np.stack([r, d, f])


def sample_camera(model: GunModel, cfg_fp, rng: np.random.Generator, size: tuple[int, int],
                  side: str = "front") -> Camera:
    """Kamera bag og over våbnet, forskudt mod den synlige side ('front' = +Y)."""
    W, H = size
    sgn = 1.0 if side == "front" else -1.0
    yaw = np.deg2rad(rng.uniform(*cfg_fp.yaw_deg))
    pitch = np.deg2rad(rng.uniform(*cfg_fp.pitch_deg))
    # Log-uniform afstand: tætte kameraer (stor bagende, som i in-game-eksemplerne) er hyppigst
    lo, hi = np.log(cfg_fp.dist_gunlen[0]), np.log(cfg_fp.dist_gunlen[1])
    dist = float(np.exp(rng.uniform(lo, hi))) * model.length
    rec = model.rear
    rear = np.array([-rec.fx1, 0.0, -rec.fy_top])
    C = rear + dist * np.array([-np.cos(pitch) * np.cos(yaw), sgn * np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    # Øjet sidder ved siden af og over våbnet, ikke inde i det. Minimumsafstande målt på
    # seed_661-ingame (dust coverets kanter): ca. 3 halve bredder ude og 2 over toppen (her 2,5–5 og 1–2,5).
    C[1] = sgn * max(abs(C[1]), rng.uniform(2.5, 5.0) * rec.half_w)
    C[2] = max(C[2], rear[2] + rng.uniform(1.0, 2.5) * rec.half_w)
    # Kig næsten parallelt med våbnet (som et viewmodel): løbets forsvindingspunkt lander
    # nær skærmens midte, og våbnet strækker sig derfra ned mod hjørnet. Den nære ende
    # (receiverens bagende) må gerne være stor og beskåret af skærmkanten.
    ly, lp = np.deg2rad(rng.uniform(-5, 5)), np.deg2rad(rng.uniform(0, 12))
    fwd = np.array([np.cos(lp) * np.cos(ly), -sgn * np.cos(lp) * np.sin(ly), -np.sin(lp)])
    R = look_rotation(fwd, rng.uniform(*cfg_fp.roll_deg))
    fpx = (W / 2) / np.tan(np.deg2rad(rng.uniform(*cfg_fp.fov_deg)) / 2)
    cx, cy = W * rng.uniform(0.45, 0.55), H * rng.uniform(0.45, 0.55)
    K = np.array([[fpx, 0, cx], [0, fpx, cy], [0, 0, 1.0]])
    return Camera(R, C, K, size)


def face_homography(face: Face, cam: Camera) -> np.ndarray:
    """Tekstur-pixel (u, v, 1) → skærm (homogen)."""
    M = np.stack([cam.R @ face.eU, cam.R @ face.eV, cam.R @ (face.O - cam.C)], axis=1)
    return cam.K @ M


def clip_near(poly_cam: np.ndarray, near: float = NEAR) -> np.ndarray:
    """Sutherland–Hodgman mod planet z = near (beholder z ≥ near)."""
    out = []
    n = len(poly_cam)
    for i in range(n):
        a, b = poly_cam[i], poly_cam[(i + 1) % n]
        ia, ib = a[2] >= near, b[2] >= near
        if ia:
            out.append(a)
        if ia != ib:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def is_front_facing(face: Face, cam: Camera) -> bool:
    return float(np.dot(face.normal, cam.C - face.O)) > 0


@dataclass
class RenderedFace:
    face: Face
    polygon: np.ndarray    # klippet polygon i skærmkoordinater
    depth: float
    roi: tuple[int, int, int, int]
    rgba: np.ndarray       # float32 RGBA i ROI (alpha 0..1)


def render_face(face: Face, tex: np.ndarray, cam: Camera) -> RenderedFace | None:
    """Projicér én flade. tex = hele referencen (H×W×4 uint8 eller float)."""
    if not is_front_facing(face, cam):
        return None
    corners = np.array([[face.u0, face.v0], [face.u1, face.v0], [face.u1, face.v1], [face.u0, face.v1]])
    world = face.O + corners[:, :1] * face.eU + corners[:, 1:] * face.eV
    pc = clip_near(cam.to_cam(world))
    if len(pc) < 3:
        return None
    poly = cam.project(pc)
    W, H = cam.size
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    # Udsnit af tekstur (kun fladens rektangel) + translation i homografien
    u0, u1 = int(np.floor(max(face.u0, 0))), int(np.ceil(min(face.u1, tex.shape[1])))
    v0, v1 = int(np.floor(max(face.v0, 0))), int(np.ceil(min(face.v1, tex.shape[0])))
    if u1 - u0 < 2 or v1 - v0 < 2:
        return None
    sub = tex[v0:v1, u0:u1]
    Hm = face_homography(face, cam) @ np.array([[1, 0, u0], [0, 1, v0], [0, 0, 1.0]])
    Hm = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ Hm
    warped = cv2.warpPerspective(sub, Hm, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    if tex.dtype == np.uint8:  # konvention: RGB 0..255, alpha 0..1
        warped[..., 3] /= 255.0
    clip = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(clip, [np.round(poly - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], 1)
    warped[..., 3] *= clip
    return RenderedFace(face, poly, float(pc[:, 2].mean()), (x0, y0, x1, y1), warped)


def render_gun(model: GunModel, textures: dict[str, np.ndarray], cam: Camera,
               shade=None) -> tuple[list[RenderedFace], np.ndarray]:
    """Rendér alle synlige flader. Returnerer (flader sorteret fjern→nær, RGBA float-lag i skærm)."""
    W, H = cam.size
    faces = [r for f in model.faces() if (r := render_face(f, textures[f.view], cam)) is not None]
    faces.sort(key=lambda r: -r.depth)
    layer = np.zeros((H, W, 4), np.float32)
    for r in faces:
        x0, y0, x1, y1 = r.roi
        src = r.rgba
        if shade is not None:
            src = shade(r, cam)
        a = src[..., 3:4]
        dst = layer[y0:y1, x0:x1]
        dst[..., :3] = src[..., :3] * a + dst[..., :3] * (1 - a)
        dst[..., 3:4] = a + dst[..., 3:4] * (1 - a)
    return faces, layer

"""Fase 2 – fælles byggeklodser til den syntetiske query-generator.

Konventioner: billeder er float32 RGB 0..255; RGBA-lag har alpha 0..1.
Farve-augmentation er ALTID global (samme transformation for hele billedet);
lokale hue-ændringer er forbudt, og hue-rotation er hårdt begrænset til ±15°.
"""
from __future__ import annotations

import string
from pathlib import Path

import cv2
import numpy as np

from chseed.config import HUE_HARD_LIMIT_DEG

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# --------------------------------------------------------------------------- assets
class Assets:
    """Valgfrie baggrunde og stickers fra disk (tomme mapper → procedural)."""

    def __init__(self, backgrounds_dir: Path, stickers_dir: Path):
        self.backgrounds = sorted(p for p in Path(backgrounds_dir).glob("*") if p.suffix.lower() in IMG_EXT) \
            if Path(backgrounds_dir).is_dir() else []
        self.stickers = sorted(Path(stickers_dir).glob("*.png")) if Path(stickers_dir).is_dir() else []

    def background(self, rng: np.random.Generator, W: int, H: int) -> np.ndarray:
        if self.backgrounds and rng.random() < 0.8:
            im = cv2.imread(str(self.backgrounds[rng.integers(len(self.backgrounds))]), cv2.IMREAD_COLOR)
            if im is not None:
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                s = max(W / im.shape[1], H / im.shape[0]) * rng.uniform(1.0, 1.6)
                im = cv2.resize(im, (max(W, round(im.shape[1] * s)), max(H, round(im.shape[0] * s))))
                y, x = rng.integers(0, im.shape[0] - H + 1), rng.integers(0, im.shape[1] - W + 1)
                return im[y:y + H, x:x + W].astype(np.float32)
        return procedural_background(rng, W, H)

    def sticker(self, rng: np.random.Generator, w: int, h: int, holo: bool) -> np.ndarray:
        if self.stickers and rng.random() < 0.7:
            im = cv2.imread(str(self.stickers[rng.integers(len(self.stickers))]), cv2.IMREAD_UNCHANGED)
            if im is not None and im.ndim == 3 and im.shape[2] == 4:
                im = cv2.cvtColor(cv2.resize(im, (w, h)), cv2.COLOR_BGRA2RGBA).astype(np.float32)
                im[..., 3] /= 255
                if holo:
                    im = _holo_overlay(im, rng)
                return im
        return procedural_sticker(rng, w, h, holo)


def put_text(img: np.ndarray, txt: str, org: tuple[int, int], scale: float, color, thick: int = 1) -> None:
    """cv2.putText for float-billeder (OpenCV kræver uint8): tegn som maske og blend ind."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, int(thick))
    (tw, th), base = cv2.getTextSize(txt, font, scale, thick)
    x, y = int(org[0]), int(org[1])
    rx0, ry0, rx1, ry1 = x - thick - 1, y - th - thick - 1, x + tw + thick + 1, y + base + thick + 1
    mask = np.zeros((ry1 - ry0, rx1 - rx0), np.uint8)
    cv2.putText(mask, txt, (x - rx0, y - ry0), font, scale, 255, thick, cv2.LINE_AA)
    H, W = img.shape[:2]
    cx0, cy0, cx1, cy1 = max(rx0, 0), max(ry0, 0), min(rx1, W), min(ry1, H)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    a = (mask[cy0 - ry0:cy1 - ry0, cx0 - rx0:cx1 - rx0].astype(np.float32) / 255)[..., None]
    col = np.asarray(color, np.float32)[: img.shape[2]]
    reg = img[cy0:cy1, cx0:cx1]
    reg[:] = reg * (1 - a) + col * a


# ----------------------------------------------------------------------- baggrunde
def _rand_color(rng, lo=20, hi=235) -> np.ndarray:
    return rng.uniform(lo, hi, 3).astype(np.float32)


def _map_color(rng, lo=40, hi=220) -> np.ndarray:
    """Dæmpet farve som på CS2-maps (sten, sand, himmel, beton): blandet mod grå."""
    c = _rand_color(rng, lo, hi)
    k = rng.uniform(0.5, 0.9)
    return (c * (1 - k) + c.mean() * k).astype(np.float32)


def procedural_background(rng: np.random.Generator, W: int, H: int) -> np.ndarray:
    """Gradienter, slørede farveflader, sten/mur-look eller himmel/jord + støj."""
    kind = rng.integers(6)
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    if kind == 0:  # himmel → horisont → jord
        sky, ground = _map_color(rng, 120, 230), _map_color(rng, 40, 180)
        hor = rng.uniform(0.3, 0.7)
        t = np.clip((yy - hor) * rng.uniform(4, 20) + 0.5, 0, 1)
        img = sky * (1 - t) + ground * t + np.zeros((H, W, 3), np.float32)
    elif kind == 1:  # mur af sten/klodser
        base = _map_color(rng, 90, 210)
        img = np.empty((H, W, 3), np.float32)
        img[:] = base * 0.8
        bh = int(rng.uniform(0.05, 0.2) * H) + 4
        bw = int(bh * rng.uniform(1.2, 3.0))
        for r, y in enumerate(range(0, H, bh)):
            off = (r % 2) * bw // 2
            for x in range(-off, W, bw):
                c = base * rng.uniform(0.75, 1.15) + rng.normal(0, 6, 3)
                cv2.rectangle(img, (x + 2, y + 2), (x + bw - 2, y + bh - 2), c.tolist(), -1)
    elif kind == 2:  # slørede farveflader
        img = np.empty((H, W, 3), np.float32)
        img[:] = _map_color(rng)
        for _ in range(rng.integers(3, 9)):
            c = (int(rng.integers(W)), int(rng.integers(H)))
            ax = (int(rng.uniform(0.1, 0.6) * W), int(rng.uniform(0.1, 0.6) * H))
            cv2.ellipse(img, c, ax, float(rng.uniform(0, 180)), 0, 360, _map_color(rng).tolist(), -1)
    elif kind in (4, 5):  # asfalt/gulv med skygger, striber og kasser (skarpe rette linjer som på maps)
        img = np.empty((H, W, 3), np.float32)
        img[:] = _map_color(rng, 70, 190)
        L = int(1.5 * max(H, W))
        for _ in range(int(rng.integers(1, 4))):
            ang, col = rng.uniform(0, np.pi), _map_color(rng, 30, 230) if rng.random() < 0.7 else _rand_color(rng)
            th, gap = max(1, int(rng.uniform(0.004, 0.08) * L)), rng.uniform(0.08, 0.4) * L
            d, nrm = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
            for k in range(int(rng.integers(1, 7))):
                c = np.array([W / 2, H / 2]) + nrm * ((k - 2) * gap + rng.uniform(-0.2, 0.2) * gap)
                cv2.line(img, tuple(int(v) for v in c - d * L), tuple(int(v) for v in c + d * L), col.tolist(), th)
        for _ in range(int(rng.integers(0, 5))):
            x, y = int(rng.integers(W)), int(rng.integers(H))
            cv2.rectangle(img, (x, y), (x + int(rng.uniform(.05, .5) * W), y + int(rng.uniform(.05, .5) * H)),
                          _map_color(rng).tolist(), -1)
        img += cv2.resize(rng.normal(0, rng.uniform(4, 16), (max(2, H // 2), max(2, W // 2), 1)).astype(np.float32),
                          (W, H))[..., None]
        s = rng.uniform(0, 2.5)
        return np.clip(cv2.GaussianBlur(img, (0, 0), s) if s > 0.4 else img, 0, 255)
    else:  # lodret/vandret gradient
        a, b = _map_color(rng), _map_color(rng)
        t = yy if rng.random() < 0.5 else np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
        img = a * (1 - t) + b * t + np.zeros((H, W, 3), np.float32)
    k = int(rng.uniform(0.005, 0.03) * max(W, H)) * 2 + 1
    img = cv2.GaussianBlur(img, (k, k), 0)
    small = rng.normal(0, rng.uniform(2, 8), (max(2, H // 8), max(2, W // 8), 3)).astype(np.float32)
    img += cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC) + rng.normal(0, 2, (H, W, 3)).astype(np.float32)
    return np.clip(img, 0, 255)


# ------------------------------------------------------------------------ stickers
def _holo_overlay(st: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Regnbue-gradient, der 'skifter med vinklen' (tilfældig retning/fase)."""
    h, w = st.shape[:2]
    th = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx * np.cos(th) + yy * np.sin(th)) / max(h, w)
    hue = ((t * rng.uniform(1, 3) + rng.uniform(0, 1)) % 1.0) * 180
    hsv = np.stack([hue, np.full_like(hue, rng.uniform(120, 200)), np.full_like(hue, 255)], -1).astype(np.uint8)
    rainbow = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)
    k = rng.uniform(0.4, 0.8)
    st[..., :3] = st[..., :3] * (1 - k) + rainbow * k
    return st


def procedural_sticker(rng: np.random.Generator, w: int, h: int, holo: bool) -> np.ndarray:
    w, h = max(w, 6), max(h, 6)
    a = np.zeros((h, w), np.uint8)
    kind = rng.integers(4)
    if kind == 0:
        cv2.ellipse(a, (w // 2, h // 2), (w // 2 - 1, h // 2 - 1), 0, 0, 360, 255, -1)
    elif kind == 1:
        r = max(2, min(w, h) // 5)
        cv2.rectangle(a, (r, 0), (w - r, h), 255, -1)
        cv2.rectangle(a, (0, r), (w, h - r), 255, -1)
        for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
            cv2.circle(a, (cx, cy), r, 255, -1)
    elif kind == 2:  # stjerne
        n = int(rng.integers(5, 9))
        ang = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
        rad = np.where(np.arange(2 * n) % 2 == 0, 1.0, rng.uniform(0.4, 0.7))
        pts = np.stack([w / 2 + rad * np.cos(ang) * w / 2, h / 2 + rad * np.sin(ang) * h / 2], 1)
        cv2.fillPoly(a, [pts.astype(np.int32)], 255)
    else:  # klat
        n = int(rng.integers(6, 12))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = rng.uniform(0.6, 1.0, n)
        pts = np.stack([w / 2 + rad * np.cos(ang) * w / 2, h / 2 + rad * np.sin(ang) * h / 2], 1)
        cv2.fillPoly(a, [pts.astype(np.int32)], 255)
    rgb = np.empty((h, w, 3), np.float32)
    c1, c2 = _rand_color(rng, 0, 255), _rand_color(rng, 0, 255)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    rgb[:] = c1 * (1 - t) + c2 * t if rng.random() < 0.5 else c1
    # hvid kant (typisk for CS-stickers) + tekst/streger
    edge = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    if rng.random() < 0.6:
        rgb[edge] = 240
    for _ in range(rng.integers(0, 3)):
        txt = "".join(rng.choice(list(string.ascii_uppercase), int(rng.integers(2, 6))))
        put_text(rgb, txt, (int(rng.uniform(0, w * 0.3)), int(rng.uniform(h * 0.4, h * 0.9))),
                 max(0.2, h / 60), _rand_color(rng, 0, 255), max(1, h // 30))
    # gloss
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    rgb += 255 * rng.uniform(0, 0.3) * np.clip(1 - np.abs(xx - rng.uniform(0, 1)) * 4, 0, 1)
    st = np.dstack([np.clip(rgb, 0, 255), a.astype(np.float32) / 255])
    if holo:
        st = _holo_overlay(st, rng)
    return st


def paste_rgba(dst: np.ndarray, src: np.ndarray, x: int, y: int, clip_alpha: np.ndarray | None = None) -> None:
    """Alpha-blend src (h×w×4, alpha 0..1) ind i dst (RGBA float) med øverste venstre hjørne (x, y)."""
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4].copy()
    if clip_alpha is not None:
        a *= clip_alpha[y0:y1, x0:x1, None]
    d = dst[y0:y1, x0:x1]
    d[..., :3] = s[..., :3] * a + d[..., :3] * (1 - a)


def rotate_rgba(st: np.ndarray, deg: float) -> np.ndarray:
    h, w = st.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c) + 1, int(h * c + w * s) + 1
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(st, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))


# ------------------------------------------------------- okklusion i teksturrum
def _random_point(mask: np.ndarray, rng: np.random.Generator) -> tuple[int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    i = rng.integers(len(xs))
    return int(xs[i]), int(ys[i])


def occlude_texture(tex: np.ndarray, vparts, info: np.ndarray, rng: np.random.Generator, occ,
                    assets: Assets, hard: bool = False, stickers: bool = True, stattrak: bool = True) -> np.ndarray:
    """Stickers, StatTrak, slid og random erasing på en reference (RGBA float, alpha 0..1).

    Alt placeres i teksturrummet, så det følger fladens perspektiv ved projektion.
    stickers/stattrak=False for genstande, der ikke kan have dem (knive, handsker).
    """
    fg = tex[..., 3] > 0.5
    parts = [p for n, p in vparts.parts.items() if p.informative and n != "stattrak_zone"]
    masks = {p.name: p.mask(vparts.size) & info for p in parts}
    areas = np.array([masks[p.name].sum() for p in parts], np.float64)
    p_sticker = min(1.0, occ.sticker_prob * (1.6 if hard else 1.0))
    if stickers and parts and rng.random() < p_sticker:
        n = int(rng.choice([1, 2, 3, 4, 5], p=[0.45, 0.25, 0.15, 0.1, 0.05]))
        for _ in range(n):
            part = parts[rng.choice(len(parts), p=areas / areas.sum())]
            pt = _random_point(masks[part.name], rng)
            if pt is None:
                continue
            area = rng.uniform(0.03, 0.15) * masks[part.name].sum()
            asp = rng.uniform(0.6, 1.6)
            w, h = int(np.sqrt(area * asp)), int(np.sqrt(area / asp))
            st = assets.sticker(rng, w, h, holo=rng.random() < occ.holo_frac)
            st = rotate_rgba(st, rng.uniform(-30, 30))
            paste_rgba(tex, st, pt[0] - st.shape[1] // 2, pt[1] - st.shape[0] // 2, clip_alpha=fg)
    zone = vparts.parts.get("stattrak_zone")
    if stattrak and zone is not None and rng.random() < occ.stattrak_prob * (1.6 if hard else 1.0):
        x0, y0, x1, y1 = zone.bbox()
        w, h = int((x1 - x0) * rng.uniform(0.7, 1.0)), int((y1 - y0) * rng.uniform(0.7, 1.0))
        box = np.zeros((h, w, 4), np.float32)
        box[..., :3] = rng.uniform(15, 50)
        box[..., 3] = 1
        dw = max(1, w // 6)
        for i in range(int(rng.integers(3, 7))):
            cx = 2 + i * dw
            if cx + dw > w:
                break
            put_text(box, str(int(rng.integers(10))), (cx, int(h * 0.65)), max(0.2, h / 70),
                     (255, rng.uniform(110, 170), 20, 1), max(1, h // 25))
        paste_rgba(tex, box, x0 + int(rng.integers(0, max(1, x1 - x0 - w))), y0 + int(rng.integers(0, max(1, y1 - y0 - h))))
    if rng.random() < 0.25:  # slid: ridser + kantslid → sølvgrå metal
        wear = np.zeros(fg.shape, np.uint8)
        H, W = fg.shape
        for _ in range(int(rng.integers(5, 40))):
            p0 = (int(rng.integers(W)), int(rng.integers(H)))
            p1 = (p0[0] + int(rng.normal(0, 40)), p0[1] + int(rng.normal(0, 15)))
            cv2.line(wear, p0, p1, 1, int(rng.integers(1, 4)))
        er = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=int(rng.integers(1, 3)))
        edge = fg & (er == 0)
        noise = cv2.resize(rng.random((H // 8 + 1, W // 8 + 1)).astype(np.float32), (W, H)) > rng.uniform(0.4, 0.8)
        sel = ((wear > 0) | (edge & noise)) & info
        tex[sel, :3] = rng.uniform(150, 200) + rng.normal(0, 8, (sel.sum(), 1))
    if parts and rng.random() < 0.15:  # random erasing (maks 10 % af en del)
        part = parts[rng.integers(len(parts))]
        pt = _random_point(masks[part.name], rng)
        if pt is not None:
            area = rng.uniform(0.02, 0.10) * masks[part.name].sum()
            w = int(np.sqrt(area * rng.uniform(0.5, 2)))
            h = int(area / max(w, 1))
            x0, y0 = pt[0] - w // 2, pt[1] - h // 2
            sl = (slice(max(y0, 0), max(y0 + h, 0)), slice(max(x0, 0), max(x0 + w, 0)))
            sub = tex[sl]
            m = sub[..., 3] > 0.5
            sub[m, :3] = rng.uniform(0, 255, 3) if rng.random() < 0.5 else rng.uniform(0, 255, (m.sum(), 3))
    return tex


# ------------------------------------------------------------------- shading
def metal_tone(tex: np.ndarray, info: np.ndarray, rng: np.random.Generator, bevel: bool) -> np.ndarray:
    """In-game-lys på en reference (RGBA float, alpha 0..1), i teksturrummet så det følger fladen.

    Referencerne er fladt og lyst renderet; i spillet er metallet målt til ca. 0,65·c² (guld bliver
    oliven, lyseblå bliver dyb blå), mens flader mod lyset går mod hvid. bevel=True (knive): klingen
    deles på langs i 1–2 facetter (æg/ryg) med hver sin lysstyrke. Alle kanaler får samme kurve.
    """
    x = np.clip(tex[..., :3] / 255.0, 0, 1)
    H, W = x.shape[:2]
    g = rng.uniform(1.0, 2.5) if rng.random() < 0.8 else rng.uniform(0.7, 1.0)
    gain = np.full((H, W), np.exp(rng.uniform(np.log(0.6), np.log(1.4))), np.float32)
    spec = np.zeros((H, W), np.float32)
    xx = np.linspace(0, 1, W, dtype=np.float32)[None]
    # blødt lysfald langs våbnet
    gain *= np.exp(rng.uniform(0, 0.3) * np.sin(2 * np.pi * (xx * rng.uniform(0.3, 1.5) + rng.random())))
    if bevel and rng.random() < 0.8:
        has = info.any(0)
        top = np.where(has, info.argmax(0), 0).astype(np.float32)
        bot = np.where(has, H - 1 - info[::-1].argmax(0), 1).astype(np.float32)
        t = (np.arange(H, dtype=np.float32)[:, None] - top) / np.maximum(bot - top, 1)
        dist = cv2.distanceTransform(info.astype(np.uint8), cv2.DIST_L2, 3)
        dist /= max(float(dist.max()), 1e-6)
        for _ in range(int(rng.integers(1, 3))):
            if rng.random() < 0.6:    # plan facet over/under en linje på langs
                f = t > rng.uniform(0.15, 0.9) + rng.uniform(-0.3, 0.3) * (xx - 0.5)
                f = f if rng.random() < 0.5 else ~f
            else:                     # slebet kant af nogenlunde konstant bredde, kun på den ene side
                f = (dist < rng.uniform(0.1, 0.55)) & ((t > 0.5) == (rng.random() < 0.5))
            f = cv2.GaussianBlur((f & info).astype(np.float32), (0, 0), rng.uniform(0.4, 1.5))
            gain *= 1 + f * (np.exp(rng.uniform(np.log(0.6), np.log(3.5))) - 1)
            if rng.random() < 0.5:
                c, w = rng.uniform(0, 1), rng.uniform(0.1, 0.8)
                spec += f * rng.uniform(0.1, 0.9) * np.exp(-((xx - c) / w) ** 2)
    col = np.array([1, 1, 1], np.float32) + rng.uniform(-0.12, 0.12, 3).astype(np.float32)
    tex[..., :3] = np.clip(x ** g * gain[..., None] + spec[..., None] * col, 0, 1) * 255
    return tex


def shade_layer(rgba: np.ndarray, rng: np.random.Generator, lambert: float, spec_dir: np.ndarray,
                grazing: float) -> np.ndarray:
    """Lambert-faktor + blødt spekulært bånd langs en retning (in-place-kopi)."""
    out = rgba.copy()
    out[..., :3] *= lambert
    h, w = out.shape[:2]
    if h > 2 and w > 2:
        d = spec_dir / (np.linalg.norm(spec_dir) + 1e-9)
        nrm = np.array([-d[1], d[0]])
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = (xx - rng.uniform(0, w)) * nrm[0] + (yy - rng.uniform(0, h)) * nrm[1]
        width = rng.uniform(0.05, 0.3) * max(h, w)
        strength = rng.uniform(0, 0.25) * (0.5 + grazing) * (rng.random() < 0.5)
        out[..., :3] += 255 * strength * np.exp(-(dist / width) ** 2)[..., None]
    np.clip(out[..., :3], 0, 255, out=out[..., :3])
    return out


def composite(bg: np.ndarray, layer: np.ndarray, rng: np.random.Generator, env_max: float = 0.12) -> np.ndarray:
    """Læg våben-laget på baggrunden med environment-refleksion og let kant-bloom."""
    a = layer[..., 3:4]
    rgb = layer[..., :3]
    e = rng.uniform(0, env_max)
    if e > 0:
        k = int(max(bg.shape[:2]) * 0.05) * 2 + 1
        rgb = rgb * (1 - e) + cv2.GaussianBlur(bg, (k, k), 0) * e
    img = rgb * a + bg * (1 - a)
    if rng.random() < 0.3:
        s = rng.uniform(2, 8)
        halo = np.clip(cv2.GaussianBlur(a[..., 0], (0, 0), s) - a[..., 0], 0, 1)
        img += halo[..., None] * rng.uniform(10, 50)
    return np.clip(img, 0, 255)


# ---------------------------------------------------------------- hånd og HUD
HAND_COLORS = [(224, 172, 105), (198, 134, 66), (141, 85, 36), (255, 219, 172),  # hud
               (30, 30, 32), (70, 90, 50), (60, 110, 190), (90, 150, 210)]       # sort/grøn/blå handske


def draw_hand(img: np.ndarray, rng: np.random.Generator, anchor: tuple[float, float], scale: float) -> None:
    """Organisk hånd/handske om et punkt (fx handguarden), med arm mod nederste billedkant."""
    H, W = img.shape[:2]
    col = np.array(HAND_COLORS[rng.integers(len(HAND_COLORS))], np.float32)
    mask = np.zeros((H, W), np.uint8)
    ax, ay = anchor
    if not np.isfinite(scale):
        return
    # Stærk perspektiv kan give en enorm skala; cv2.line tillader højst tykkelse 1024.
    s = float(np.clip(scale, 8.0, min(0.5 * max(H, W), 600.0)))
    ang = rng.uniform(-40, 40)
    cv2.ellipse(mask, (int(ax), int(ay + 0.4 * s)), (int(0.9 * s), int(0.6 * s)), ang, 0, 360, 255, -1)
    for i in range(4):  # fingre lagt hen over våbnet
        fx = ax + (i - 1.5) * 0.35 * s + rng.normal(0, 0.05 * s)
        cv2.line(mask, (int(fx), int(ay + 0.3 * s)), (int(fx + rng.normal(0, 0.15 * s)), int(ay - 0.6 * s)),
                 255, max(2, int(0.28 * s)))
    arm_end = (int(ax + rng.uniform(-1.5, 0.5) * s * 2), H + int(s))
    cv2.line(mask, (int(ax), int(ay + 0.5 * s)), arm_end, 255, max(3, int(1.3 * s)))
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), max(1.0, 0.05 * s))[..., None]
    shade = 0.75 + 0.5 * cv2.GaussianBlur(rng.random((H // 16 + 1, W // 16 + 1)).astype(np.float32), (3, 3), 0)
    shade = cv2.resize(shade, (W, H))[..., None]
    img[:] = img * (1 - m) + np.clip(col * shade, 0, 255) * m


def draw_glove(img: np.ndarray, rng: np.random.Generator, anchor: tuple[float, float], s: float) -> None:
    """Mere detaljeret hånd end draw_hand: handske i 1–3 farver med paneler, syninger, fingre/knoer,
    lys fra én side og en arm (hud eller ærme) ud af billedet. Må ikke ligne Case Hardened-mønstret."""
    if not np.isfinite(s):
        return
    H, W = img.shape[:2]
    s = float(np.clip(s, 8.0, min(0.5 * max(H, W), 500.0)))
    ax, ay = (float(np.clip(v, -2 * m, 3 * m)) for v, m in zip(anchor, (W, H)))
    skin = np.array(HAND_COLORS[rng.integers(4)], np.float32) * rng.uniform(0.6, 1.1)
    base = skin if rng.random() < 0.15 else (rng.uniform(15, 80) + rng.normal(0, 10, 3) if rng.random() < 0.65
                                            else _rand_color(rng, 20, 245))
    trim = np.array([190, 160, 60]) * rng.uniform(0.5, 1.2) if rng.random() < 0.35 else _rand_color(rng, 10, 250)
    pal = [np.clip(np.asarray(c, np.float32), 0, 255) for c in (base, trim, base * rng.uniform(0.5, 1.6))]
    ang = rng.uniform(-np.pi, np.pi)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    P = lambda u, v: tuple(int(q) for q in R @ np.array([u * s, v * s]) + [ax, ay])  # noqa: E731
    lay, mask = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.uint8)
    # arm i retning nedad/udad
    down = np.array([rng.uniform(-0.6, 1.2), 1.0])
    end = np.array([ax, ay]) + down / np.linalg.norm(down) * 2.5 * max(H, W)
    arm = (skin if rng.random() < 0.6 else _map_color(rng)).tolist()
    for tgt, c in ((lay, arm), (mask, 255)):
        cv2.line(tgt, (int(ax), int(ay)), (int(end[0]), int(end[1])), c, max(3, int(rng.uniform(0.8, 1.2) * s)))
    ax2 = (max(2, int(rng.uniform(0.7, 1.0) * s)), max(2, int(rng.uniform(0.5, 0.8) * s)))
    for tgt, c in ((lay, pal[0].tolist()), (mask, 255)):
        cv2.ellipse(tgt, P(0, 0), ax2, float(np.rad2deg(ang)), 0, 360, c, -1, cv2.LINE_AA)
    fc = skin if rng.random() < 0.3 else pal[0]
    for i in range(4):  # fingre
        u, L = -0.6 + 0.38 * i + rng.normal(0, 0.04), rng.uniform(0.6, 1.0)
        for tgt, c in ((lay, (fc * rng.uniform(0.8, 1.15)).clip(0, 255).tolist()), (mask, 255)):
            cv2.line(tgt, P(u, -0.2), P(u + rng.normal(0, 0.08), -L), c, max(2, int(0.33 * s)), cv2.LINE_AA)
        cv2.line(lay, P(u + 0.19, -0.2), P(u + 0.19, -L), (pal[0] * 0.35).tolist(), max(1, int(0.04 * s)), cv2.LINE_AA)
    for _ in range(int(rng.integers(1, 5))):  # paneler og syninger
        a, b = rng.uniform(-0.8, 0.8, 2), rng.uniform(-0.7, 0.7, 2)
        cv2.line(lay, P(a[0], b[0]), P(a[1], b[1]), pal[int(rng.integers(1, 3))].tolist(),
                 max(1, int(rng.uniform(0.03, 0.25) * s)), cv2.LINE_AA)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    la = rng.uniform(0, 2 * np.pi)
    shade = 0.85 + 0.35 * np.clip(((xx - ax) * np.cos(la) + (yy - ay) * np.sin(la)) / s, -1, 1)
    shade += cv2.resize(rng.normal(0, 0.12, (max(2, H // 6), max(2, W // 6))).astype(np.float32), (W, H))
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 0.8)[..., None]
    img[:] = img * (1 - m) + np.clip(lay * shade[..., None], 0, 255) * m


def draw_hud(img: np.ndarray, rng: np.random.Generator) -> None:
    """Bundpanel (halvtransparent) med våbennavn/ammo, scoreboard, crosshair og småtekst."""
    H, W = img.shape[:2]
    u = max(H, W) / 1000
    if rng.random() < 0.8:
        x0, x1 = int(rng.uniform(0.0, 0.25) * W), int(rng.uniform(0.5, 0.8) * W)
        y0 = int(rng.uniform(0.82, 0.92) * H)
        y1 = min(H, y0 + int(rng.uniform(0.06, 0.12) * H))
        a = rng.uniform(0.35, 0.75)
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + rng.uniform(15, 60) * a
        ty = y0 + (y1 - y0) // 2 + int(8 * u)
        put_text(img, rng.choice(["AK-47", "StatTrak AK-47", "AK-47 | Case Hardened"]),
                    (x0 + int((x1 - x0) * 0.5), ty - int(12 * u)), 0.6 * u, (235, 235, 235), max(1, int(1.5 * u)))
        put_text(img, "Case Hardened", (x0 + int((x1 - x0) * 0.5), ty + int(14 * u)), 0.55 * u,
                    (220, 120, 220), max(1, int(1.5 * u)))
        put_text(img, f"{int(rng.integers(0, 31))} | {int(rng.integers(0, 91))}",
                    (x1 + int(10 * u), ty + int(10 * u)), 1.4 * u, (235, 235, 245), max(1, int(3 * u)))
        put_text(img, str(int(rng.integers(1, 101))), (int(0.02 * W), ty + int(10 * u)), 1.2 * u,
                    (235, 235, 245), max(1, int(3 * u)))
    if rng.random() < 0.6:
        bx0, bw, bh = int(W / 2 - rng.uniform(0.08, 0.15) * W), int(rng.uniform(0.16, 0.3) * W), int(0.07 * H)
        img[0:bh, bx0:bx0 + bw] = img[0:bh, bx0:bx0 + bw] * 0.4 + 20
        put_text(img, f"{int(rng.integers(0, 13))}  {int(rng.integers(0, 2))}:{int(rng.integers(10, 60))}  "
                         f"{int(rng.integers(0, 13))}", (bx0 + int(8 * u), int(bh * 0.7)), 0.9 * u,
                    (230, 220, 160), max(1, int(2 * u)))
    if rng.random() < 0.7:
        cx, cy, L = W // 2, H // 2, int(rng.uniform(6, 14) * u)
        c = (60, 255, 200) if rng.random() < 0.5 else (240, 240, 240)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(img, (cx + dx * 3, cy + dy * 3), (cx + dx * L, cy + dy * L), c, max(1, int(1.5 * u)))
    for _ in range(int(rng.integers(0, 4))):
        txt = "".join(rng.choice(list(string.ascii_letters + " []"), int(rng.integers(5, 20))))
        put_text(img, txt, (int(rng.uniform(0, 0.7) * W), int(rng.uniform(0.05, 0.98) * H)),
                 0.4 * u, (220, 220, 220), 1)


# --------------------------------------------------------------- fotometri
def photometric(img: np.ndarray, rng: np.random.Generator, color, info: dict | None = None) -> np.ndarray:
    """Global farvetransformation – identisk for hele billedet.

    Referencerne er pastel (lav mætning). Pr.-kanal-ulineariteter og kanal-gains drejer hue
    for sådanne pixels og kan gøre guld grønligt/cyan (målt: kold 12 % ⇒ guld 44° → 78°).
    Derfor: små gains først, og lysstyrke/kontrast/gamma/tone-kurve kun på V-kanalen (hue- og
    mætningsbevarende); til sidst global hue-rotation (≤ 15°) og mætningsskalering.
    """
    assert color.hue_max_deg <= HUE_HARD_LIMIT_DEG, "hue-rotation > 15° er forbudt"
    x = img / 255.0
    cyan = rng.random() < 0.3
    t, tint = rng.uniform(-0.03, 0.03), rng.uniform(-0.015, 0.015)         # temperatur / tint
    gains = np.array([1 + t, 1 + tint, 1 - t], np.float32)
    if cyan:
        gains *= np.array([rng.uniform(0.97, 0.99), rng.uniform(1.0, 1.01), rng.uniform(1.0, 1.015)], np.float32)
    x = np.clip(x * gains, 0, 1)
    hsv = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2HSV)            # H i grader 0..360
    v = hsv[..., 2] * (1 + rng.uniform(-0.2, 0.3))                         # brightness
    m = float(v.mean())
    v = np.clip((v - m) * rng.uniform(*color.contrast) + m, 0, 1)          # contrast
    v = v ** rng.uniform(*color.gamma)                                     # gamma
    a = rng.uniform(-0.6, 0.6)                                             # monoton tone-kurve
    hsv[..., 2] = np.clip(v + a * np.sin(2 * np.pi * v) / (2 * np.pi), 0, 1)
    dh = rng.uniform(-color.hue_max_deg, color.hue_max_deg)
    if cyan:  # cyan/turkis-stik (jf. 661): blå → turkis via det globale hue-budget, guld forbliver guld
        dh = -rng.uniform(0.5, 1.0) * color.hue_max_deg
    assert abs(dh) <= HUE_HARD_LIMIT_DEG
    hsv[..., 0] = (hsv[..., 0] + dh) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(*color.saturation), 0, 1)
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if info is not None:
        info["hue_shift"] = float(dh)
    return x * 255.0


def degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Blur, motion blur, støj, nedskalering, JPEG (evt. dobbelt). Returnerer uint8."""
    H, W = img.shape[:2]
    if rng.random() < 0.7:
        s = rng.uniform(0, 1.8)
        if s > 0.3:
            img = cv2.GaussianBlur(img, (0, 0), s)
    if rng.random() < 0.2:
        k = int(rng.integers(3, 10))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, M, (k, k))
        img = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
    if rng.random() < 0.5:
        f = 1 - rng.uniform(0.15, 0.6)
        small = cv2.resize(img, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        img = img + rng.normal(0, rng.uniform(1, 8), img.shape).astype(np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(2 if rng.random() < 0.3 else (1 if rng.random() < 0.8 else 0)):
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 96))])
        out = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return out


def elastic(tex: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    """Let elastisk deformation (glat forskydningsfelt, maks `amp` px)."""
    if amp <= 0:
        return tex
    H, W = tex.shape[:2]
    g = (max(2, H // 40), max(2, W // 40))
    dx = cv2.resize(rng.uniform(-1, 1, g).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
    dy = cv2.resize(rng.uniform(-1, 1, g).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(tex, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

"""Fase 2 – syntetisk query-generator (alle skins) og uendeligt PK-datasæt.

En klasse er et (skin, seed)-par. Hver sample vælger én tilstand (fordeling pr. kind i items.yaml):
  first_person  box:  pseudo-3D-kassemodel (fp_render) i en fuld "skærm" (våben med Top-geometri)
                slab: Front/Back som skrå plade i en fuld skærm (knive, handsker)
                Begge beskæres som detektoren gør.
  inspect       50–100 % af en hel reference med moderat perspektiv
  part_crop     tæt crop af én informativ del + 0–20 % kontekst
Output: kvadratisk letterbox (input_size) uint8 RGB – samme funktion som ved inferens.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from chseed.config import Config
from chseed.data.augment import (Assets, composite, degrade, draw_glove, draw_hand, draw_hud, elastic, metal_tone,
                                 occlude_texture, photometric, shade_layer)
from chseed.data.fp_render import GunModel, face_homography, render_gun, sample_camera
from chseed.data.parts import load_parts
from chseed.data.refs import RefBank, refs_dir
from chseed.io import expand_box, letterbox

MODES = ("first_person", "inspect", "part_crop")
WORK_MAX = 1.3  # arbejdsopløsning ≤ WORK_MAX·input_size (stadig over input_size, så degradering/nedskalering virker)


def catalog_classes(cfg: Config) -> list[tuple[str, int]]:
    """Alle klasser (skin-id, seed) i katalogets rækkefølge – fra de preprocessede referencer."""
    out = []
    for it in cfg.items.items:
        p = refs_dir(cfg.artifacts, it.id) / "meta.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} mangler – kør chseed-audit og chseed-preprocess")
        out += [(it.id, int(s)) for s in json.loads(p.read_text(encoding="utf-8"))["seeds"]]
    return out


class ItemContext:
    """Alt, generatoren skal bruge for ét skin (lazy pr. worker)."""

    def __init__(self, cfg: Config, item_id: str):
        self.id = item_id
        self.kind = cfg.items.kind(item_id)
        self.bank = RefBank(refs_dir(cfg.artifacts, item_id))
        self.views = self.bank.views
        self.parts, self.geometry = load_parts(self.bank.dir / "parts.yaml")
        fg = {v: self.bank.masks(v)[0] for v in self.views}
        self.model: GunModel | None = None
        if self.kind.first_person == "box" and self.geometry and "top" in fg:
            hand_made = cfg.items.item(item_id).parts is not None
            self.model = GunModel(self.parts, self.geometry, fg) if hand_made else GunModel.auto(self.geometry, fg)
        # Greb/håndtag ≈ forgrund, der ikke varierer mellem seeds → ankerpunkter til hænder
        self._grip: dict[str, np.ndarray] = {}
        self.poses = cfg.items.poses(item_id)
        self._blades: dict[str, list[tuple[int, int, int, int]]] = {}

    def blades(self, view: str) -> list[tuple[int, int, int, int]]:
        """Bokse om klingen (to ved Shadow Daggers) hhv. hver enkelt handske."""
        if view not in self._blades:
            m = cv2.morphologyEx(self.bank.masks(view)[1 if self.kind.bevel else 0].astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            _, _, st, _ = cv2.connectedComponentsWithStats(m)
            st = st[1:]
            big = st[st[:, 4] > 0.5 * st[:, 4].max()]
            self._blades[view] = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in big]
        return self._blades[view]

    def roll(self, view: str, rng: np.random.Generator) -> float:
        """Drejning i billedplanen (grader, med uret) fra genstandens målte in-game-positurer."""
        ps = self.poses.get(view)
        if not ps:
            return float(rng.uniform(-60, 60))
        w = np.array([p[0] for p in ps])
        _, mean, sd = ps[rng.choice(len(ps), p=w / w.sum())]
        return float(rng.normal(mean, sd) if sd < 180 else rng.uniform(-180, 180))

    def grip_points(self, view: str) -> np.ndarray:
        if view not in self._grip:
            fg, info = self.bank.masks(view)
            er = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            ys, xs = np.nonzero(er & ~info)
            if len(xs) < 50:
                ys, xs = np.nonzero(fg)
            self._grip[view] = np.stack([xs, ys], 1)
        return self._grip[view]

    def views_for(self, seed: int, probs: dict[str, float]) -> tuple[list[str], np.ndarray]:
        vs = [v for v in self.views if probs.get(v, 0) > 0 and self.bank.has(v, seed)]
        p = np.array([probs[v] for v in vs], np.float64)
        return vs, p / p.sum()


class SyntheticGenerator:
    def __init__(self, cfg: Config, hard: bool = False, mode_probs: dict | None = None):
        self.cfg = cfg
        self.size = cfg.model.input_size
        self.hard = hard
        self.raw = False  # True: returnér degraderet crop uden letterbox (samme RNG-forbrug)
        self.mode_override = dict(mode_probs) if mode_probs else {}
        self.assets = Assets(cfg.resolve(cfg.data.backgrounds_dir), cfg.resolve(cfg.data.stickers_dir))
        self._ctx: dict[str, ItemContext] = {}
        occ = cfg.augment.occlusion
        f = 1.5 if hard else 1.0
        self.p_hand_fp, self.p_hand = min(1, occ.hand_prob_fp * f), min(1, 0.15 * f)
        self.p_hud_fp, self.p_hud = min(1, occ.hud_prob_fp * f), min(1, 0.2 * f)

    def ctx(self, item_id: str) -> ItemContext:
        if item_id not in self._ctx:
            self._ctx[item_id] = ItemContext(self.cfg, item_id)
        return self._ctx[item_id]

    def mode_probs(self, item_id: str) -> tuple[list[str], np.ndarray]:
        probs = {**self.ctx(item_id).kind.mode_probs, **self.mode_override}
        modes = [m for m in MODES if probs.get(m, 0) > 0]
        p = np.array([probs[m] for m in modes], np.float64)
        return modes, p / p.sum()

    # ------------------------------------------------------------------ helpers
    def texture(self, c: ItemContext, view: str, seed: int, rng: np.random.Generator) -> np.ndarray:
        tex = c.bank.rgba(view, seed).astype(np.float32)
        tex[..., 3] /= 255.0
        info = c.bank.masks(view)[1]
        tex = occlude_texture(tex, c.parts[view], info, rng, self.cfg.augment.occlusion, self.assets, self.hard,
                              stickers=c.kind.stickers, stattrak=c.kind.stattrak)
        return metal_tone(tex, info, rng, bevel=c.kind.bevel)

    @staticmethod
    def _loose_box(box, rng: np.random.Generator, W: int, H: int) -> tuple[int, int, int, int]:
        """Upræcis detektor/bruger: oftest 0–15 % luft, nogle gange meget luft eller en afskåret kant."""
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        r = rng.random()
        lo, hi = (0.0, 0.15) if r < 0.6 else ((0.0, 0.7) if r < 0.8 else (-0.15, 0.15))
        a = rng.uniform(lo, hi, 4)
        return (max(0, int(x0 - a[0] * w)), max(0, int(y0 - a[1] * h)),
                min(W, int(np.ceil(x1 + a[2] * w))), min(H, int(np.ceil(y1 + a[3] * h))))

    @staticmethod
    def _tilt(rng: np.random.Generator, max_deg: float) -> np.ndarray:
        """Rotation ud af billedplanen om en tilfældig akse i planen."""
        a, v = rng.uniform(0, 2 * np.pi), np.deg2rad(max_deg) * rng.random() ** 0.8
        return cv2.Rodrigues(np.array([np.cos(a), np.sin(a), 0.0]) * v)[0]

    def _finish(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        h, w = img.shape[:2]
        cap = WORK_MAX * self.size
        if max(h, w) > cap:
            s = cap / max(h, w)
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        out = degrade(img, rng)
        return out if self.raw else letterbox(out, self.size)

    @staticmethod
    def _screen(rng: np.random.Generator) -> tuple[int, int]:
        aspect = [16 / 9, 4 / 3, 1.0][rng.integers(3)]
        long = int(rng.integers(720, 1601))
        return long, int(round(long / aspect))

    @staticmethod
    def _occluder(img: np.ndarray, rng: np.random.Generator) -> None:
        """Mørk våbenlignende flade hen over (handsker holder altid et våben i first-person)."""
        H, W = img.shape[:2]
        cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
        ang = rng.uniform(0, np.pi)
        L, T = rng.uniform(0.4, 1.2) * max(W, H), rng.uniform(0.08, 0.25) * min(W, H)
        d, n = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
        pts = np.array([[cx, cy] + a * d * L / 2 + b * n * T / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [pts.astype(np.int32).reshape(-1, 1, 2)], 1)
        col = rng.uniform(20, 70) + rng.normal(0, 6, 3)
        img[m.astype(bool)] = np.clip(col, 0, 255)

    # -------------------------------------------------------------- tilstande
    def sample(self, item_id: str, seed: int, rng: np.random.Generator, mode: str | None = None) -> tuple[np.ndarray, dict]:
        if mode is None:
            modes, p = self.mode_probs(item_id)
            mode = modes[rng.choice(len(modes), p=p)]
        if mode == "first_person":
            return self.first_person(item_id, seed, rng)
        return self.planar(item_id, seed, rng, part_crop=(mode == "part_crop"))

    def first_person(self, item_id: str, seed: int, rng: np.random.Generator,
                     full_screen: bool = False) -> tuple[np.ndarray, dict]:
        """full_screen=True: returnér hele skærmen (ikke beskåret/letterboxet) + sand bbox
        (bruges til at måle detektorens hit-rate)."""
        c = self.ctx(item_id)
        if c.model is None:
            return self.slab(c, seed, rng, full_screen)
        fp = self.cfg.augment.first_person
        W, H = self._screen(rng)
        side = "back" if rng.random() < c.kind.alt_side_prob else "front"
        hidden = "back" if side == "front" else "front"
        tex = {side: self.texture(c, side, seed, rng), "top": self.texture(c, "top", seed, rng),
               hidden: c.bank.rgba(hidden, seed)}  # skjult side cull'es
        light = rng.normal(size=3)
        light[2] = abs(light[2]) + 0.5
        light /= np.linalg.norm(light)

        def shade(r, cam):
            f = r.face
            lam = 0.7 + 0.5 * max(0.0, float(np.dot(f.normal, light)))
            Hm = face_homography(f, cam)
            uc, vc = (f.u0 + f.u1) / 2, (f.v0 + f.v1) / 2
            p = Hm @ np.array([[uc, uc + 20], [vc, vc], [1, 1]])
            p = p[:2] / p[2]
            centre = f.O + uc * f.eU + vc * f.eV
            view = cam.C - centre
            graz = 1 - abs(float(np.dot(f.normal, view / np.linalg.norm(view))))
            return shade_layer(r.rgba, rng, lam, p[:, 1] - p[:, 0], graz)

        for _ in range(6):
            cam = sample_camera(c.model, fp, rng, (W, H), side=side)
            faces, layer = render_gun(c.model, tex, cam, shade=shade)
            if (layer[..., 3] > 0.5).sum() > 0.02 * W * H:
                break
        ys, xs = np.nonzero(layer[..., 3] > 0.3)
        if len(xs) == 0:  # ekstremt usandsynligt – fald tilbage til inspect
            return self.planar(item_id, seed, rng, part_crop=False)
        gt = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        x0, y0, x1, y1 = (0, 0, W, H) if full_screen else expand_box(gt, rng.uniform(0, 0.15), W, H)
        sc = self._work_scale(x1 - x0, y1 - y0, full_screen)
        lay = self._resize(layer[y0:y1, x0:x1], sc)
        img = composite(self.assets.background(rng, lay.shape[1], lay.shape[0]), lay, rng)
        if c.kind.hands and rng.random() < self.p_hand_fp:
            hg = c.model.grip
            fx = 0.5 * (hg.fx0 + hg.fx1)
            sgn = 1 if side == "front" else -1
            pts = np.array([[-fx, sgn * hg.half_w, -60.0], [-fx, sgn * hg.half_w, -130.0]])
            pc = cam.to_cam(pts)
            if (pc[:, 2] > 5).all():
                a, b = cam.project(pc)
                draw_hand(img, rng, ((a[0] - x0) * sc, (b[1] - y0) * sc), 0.8 * sc * float(np.linalg.norm(b - a)))
        return self._fp_finish(img, rng, (W, H), (x0, y0, x1, y1), gt, side, full_screen, sc)

    def _work_scale(self, w: int, h: int, full_screen: bool) -> float:
        """Arbejd i ≤ WORK_MAX·input_size: baggrund, compositing, fotometri og HUD er de dyre trin,
        og croppet nedskaleres alligevel bagefter (full_screen beholder fuld opløsning)."""
        return 1.0 if full_screen else min(1.0, WORK_MAX * self.size / max(w, h))

    @staticmethod
    def _resize(a: np.ndarray, s: float) -> np.ndarray:
        if s >= 1.0:
            return a
        return cv2.resize(a, (max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s))), interpolation=cv2.INTER_AREA)

    def _fp_finish(self, img, rng, screen, crop, gt, side, full_screen, sc: float = 1.0):
        W, H = screen
        x0, y0, x1, y1 = crop
        img = photometric(img, rng, self.cfg.augment.color)
        if rng.random() < self.p_hud_fp:  # HUD tegnes på hele (skalerede) skærm og beskæres som våbnet
            h, w = img.shape[:2]
            oy, ox = round(y0 * sc), round(x0 * sc)
            scr = np.zeros((max(round(H * sc), oy + h), max(round(W * sc), ox + w), 3), np.float32)
            scr[oy:oy + h, ox:ox + w] = img
            draw_hud(scr, rng)
            img = scr[oy:oy + h, ox:ox + w]
        meta = {"mode": "first_person", "side": side, "crop": [x0, y0, x1, y1], "screen": [W, H], "gt_box": gt}
        if full_screen:
            return degrade(img, rng), meta
        return self._finish(img, rng), meta

    def slab(self, c: ItemContext, seed: int, rng: np.random.Generator, full_screen: bool) -> tuple[np.ndarray, dict]:
        """Front/Back som plan plade i 3D, set gennem et perspektivkamera og ofte beskåret af skærmkanten."""
        W, H = self._screen(rng)
        side = "back" if rng.random() < c.kind.alt_side_prob else "front"
        tex = self.texture(c, side, seed, rng)
        if rng.random() < 0.3:
            tex = elastic(tex, rng, rng.uniform(0.5, 2.0))
        th, tw = tex.shape[:2]
        f = (W / 2) / np.tan(np.deg2rad(rng.uniform(*self.cfg.augment.first_person.fov_deg)) / 2)
        corners = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
        for _ in range(6):
            roll = np.deg2rad(c.roll(side, rng))
            Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
            P = np.c_[corners - [tw / 2, th / 2], np.zeros(4)] @ (self._tilt(rng, 72) @ Rz).T
            target = rng.uniform(0.35, 1.1) * W           # længste side på skærmen (før perspektiv)
            d = max(f * max(tw, th) / target, float(-P[:, 2].min()) + 0.2 * max(tw, th))
            Z = P[:, 2] + d
            cx, cy = rng.uniform(0.35, 0.85) * W, rng.uniform(0.4, 0.95) * H   # oftest nederst til højre
            dst = np.c_[f * P[:, 0] / Z + cx, f * P[:, 1] / Z + cy].astype(np.float32)
            bx0, by0 = np.floor(np.maximum(dst.min(0), 0)).astype(int)
            bx1, by1 = np.ceil(np.minimum(dst.max(0), [W, H])).astype(int)
            if bx1 - bx0 < 16 or by1 - by0 < 16:
                continue
            Hm = cv2.getPerspectiveTransform(corners, (dst - [bx0, by0]).astype(np.float32))
            lay = cv2.warpPerspective(tex, Hm, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
            if (lay[..., 3] > 0.5).sum() > 0.02 * W * H:
                break
        ys, xs = np.nonzero(lay[..., 3] > 0.3)
        if len(xs) == 0:
            return self.planar(c.id, seed, rng, part_crop=False)
        gt = [int(xs.min()) + bx0, int(ys.min()) + by0, int(xs.max()) + 1 + bx0, int(ys.max()) + 1 + by0]
        box = gt
        if rng.random() < 0.5:  # detektoren rammer tit kun klingen/den ene handske
            bl = c.blades(side)
            u0, v0, u1, v1 = bl[rng.integers(len(bl))]
            q = cv2.perspectiveTransform(np.float32([[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]]), Hm)[0] + [bx0, by0]
            b = [*np.maximum(q.min(0), gt[:2]).astype(int), *np.minimum(q.max(0), gt[2:]).astype(int)]
            if b[2] - b[0] > 24 and b[3] - b[1] > 24:
                box = b
        x0, y0, x1, y1 = (0, 0, W, H) if full_screen else self._loose_box(box, rng, W, H)
        if x1 - x0 < 16 or y1 - y0 < 16:
            x0, y0, x1, y1 = expand_box(gt, 0.05, W, H)
        sc = self._work_scale(x1 - x0, y1 - y0, full_screen)
        lay = shade_layer(self._resize(lay, sc), rng, rng.uniform(0.8, 1.15), rng.normal(size=2), rng.uniform(0, 1))
        canvas = np.zeros((max(1, round((y1 - y0) * sc)), max(1, round((x1 - x0) * sc)), 4), np.float32)
        oy, ox = round((by0 - y0) * sc), round((bx0 - x0) * sc)  # pladens hjørne i det skalerede crop
        sy0, sx0 = max(0, -oy), max(0, -ox)
        ty0, tx0 = max(0, oy), max(0, ox)
        hh = min(lay.shape[0] - sy0, canvas.shape[0] - ty0)
        ww = min(lay.shape[1] - sx0, canvas.shape[1] - tx0)
        if hh > 0 and ww > 0:
            canvas[ty0:ty0 + hh, tx0:tx0 + ww] = lay[sy0:sy0 + hh, sx0:sx0 + ww]
        bg = self.assets.background(rng, canvas.shape[1], canvas.shape[0])
        if c.kind.hands and rng.random() < 0.35:  # den anden hånd (bag våbnet)
            draw_glove(bg, rng, (rng.uniform(-0.1, 1.1) * bg.shape[1], rng.uniform(0.2, 1.2) * bg.shape[0]),
                       rng.uniform(0.08, 0.35) * max(bg.shape[:2]))
        img = composite(bg, canvas, rng)
        if c.kind.hands and rng.random() < self.p_hand_fp:
            g = c.grip_points(side)
            gx, gy = g[rng.integers(len(g))]
            q = (cv2.perspectiveTransform(np.float32([[[gx, gy]]]), Hm)[0, 0] + [bx0 - x0, by0 - y0]) * sc
            size = max(gt[2] - gt[0], gt[3] - gt[1]) * sc
            (draw_glove if rng.random() < 0.8 else draw_hand)(img, rng, (float(q[0]), float(q[1])),
                                                              rng.uniform(0.08, 0.2) * size)
        if not c.kind.hands and rng.random() < 0.5:
            self._occluder(img, rng)
        return self._fp_finish(img, rng, (W, H), (x0, y0, x1, y1), gt, side, full_screen, sc)

    def planar(self, item_id: str, seed: int, rng: np.random.Generator, part_crop: bool) -> tuple[np.ndarray, dict]:
        c = self.ctx(item_id)
        vs, vp_ = c.views_for(seed, c.kind.view_probs)
        view = vs[rng.choice(len(vs), p=vp_)]
        tex = self.texture(c, view, seed, rng)
        if rng.random() < 0.5:
            tex = elastic(tex, rng, rng.uniform(0.5, 3.0))
        vp = c.parts[view]
        fg = c.bank.masks(view)[0]
        ys, xs = np.nonzero(fg)
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        cands = [p for n, p in vp.parts.items() if p.informative and n not in ("stattrak_zone", "buttplate")]
        if part_crop and cands:
            part = cands[rng.integers(len(cands))]
            win = expand_box(part.bbox(), rng.uniform(0, 0.2), fg.shape[1], fg.shape[0])
        else:
            f = rng.uniform(0.5, 1.0)
            ww = (bx1 - bx0) * f
            wx0 = bx0 + rng.uniform(0, (bx1 - bx0) - ww)
            fh = rng.uniform(0.7, 1.0)
            wh = (by1 - by0) * fh
            wy0 = by0 + rng.uniform(0, (by1 - by0) - wh)
            win = (wx0, wy0, wx0 + ww, wy0 + wh)
        wx0, wy0, wx1, wy1 = win
        src = np.float32([[wx0, wy0], [wx1, wy0], [wx1, wy1], [wx0, wy1]])
        S = min(self.size * rng.uniform(0.5, 1.3) * 1.5, WORK_MAX * self.size / 1.3)
        s = S / max(wx1 - wx0, wy1 - wy0)
        th = np.deg2rad(c.roll(view, rng) if c.poses.get(view) else rng.normal(0, 22))
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        ctr = src.mean(0)
        p3 = np.c_[((src - ctr) * s) @ Rm.T, np.zeros(4)] @ self._tilt(rng, 60).T
        dst = p3[:, :2] / (1 + p3[:, 2:] / (S * rng.uniform(1.0, 4.0)))
        j = rng.uniform(0, 0.1) * min(S, np.ptp(dst[:, 0]), np.ptp(dst[:, 1]))
        dst += rng.uniform(-j, j, dst.shape)
        dst -= dst.min(0)
        m = rng.uniform(0.03, 0.15) * S
        dst += m
        cw, ch = int(dst[:, 0].max() + m), int(dst[:, 1].max() + m)
        Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        layer = cv2.warpPerspective(tex, Hm, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        layer = shade_layer(layer, rng, rng.uniform(0.8, 1.15), rng.normal(size=2), rng.uniform(0, 1))
        img = composite(self.assets.background(rng, cw, ch), layer, rng)
        if c.kind.hands and rng.random() < self.p_hand:
            hg = vp.parts.get("handguard_wood") or vp.parts.get("handguard_top")
            if hg is not None:  # AK-47: hånd om handguarden
                hx0, hy0, hx1, hy1 = hg.bbox()
                pts = [[(hx0 + hx1) / 2, hy1], [(hx0 + hx1) / 2, hy0]]
            else:  # øvrige: hånd om et punkt på grebet/håndtaget
                g = c.grip_points(view)
                gx, gy = g[rng.integers(len(g))]
                pts = [[gx, gy], [gx, gy - 0.25 * (by1 - by0)]]
            p = cv2.perspectiveTransform(np.float32([pts]), Hm)[0]
            if 0 <= p[0, 0] < cw and 0 <= p[0, 1] < ch:
                (draw_glove if rng.random() < 0.6 else draw_hand)(img, rng, (float(p[0, 0]), float(p[0, 1])), 0.6 * float(np.linalg.norm(p[0] - p[1])))
        img = photometric(img, rng, self.cfg.augment.color)
        if rng.random() < self.p_hud:
            draw_hud(img, rng)
        return self._finish(img, rng), {"mode": "part_crop" if part_crop else "inspect", "view": view}


class PKBatches(IterableDataset):
    """Uendelig strøm af færdige batches: P klasser × K syntetiske samples (ny augmentation hver gang).

    `classes` er listen af (skin-id, seed); label = indeks i listen. Hver DataLoader-worker
    bygger hele batches (brug batch_size=None).
    """

    def __init__(self, cfg: Config, classes: list[tuple[str, int]], P: int, K: int, base_seed: int,
                 mode_probs: dict | None = None):
        self.cfg, self.classes, self.P, self.K = cfg, classes, P, K
        self.base_seed, self.mode_probs = base_seed, mode_probs
        self.gen: SyntheticGenerator | None = None

    def __iter__(self):
        cv2.setNumThreads(1)
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng([self.base_seed, wid])
        if self.gen is None:
            self.gen = SyntheticGenerator(self.cfg, mode_probs=self.mode_probs)
        while True:
            idx = rng.choice(len(self.classes), self.P, replace=False)
            imgs, labels = [], []
            for i in idx:
                item_id, seed = self.classes[i]
                for _ in range(self.K):
                    img, _ = self.gen.sample(item_id, seed, rng)
                    imgs.append(img)
                    labels.append(int(i))
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
            yield x, torch.tensor(labels, dtype=torch.long)

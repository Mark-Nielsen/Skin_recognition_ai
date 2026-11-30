"""Fase 2 – syntetisk query-generator og uendeligt PK-datasæt.

Hver sample vælger én tilstand:
  first_person  pseudo-3D-render (fp_render) i en fuld "skærm", beskåret som detektoren gør
  inspect       50–100 % af en hel reference (Front/Back/Top) med moderat perspektiv
  part_crop     tæt crop af én informativ del + 0–20 % kontekst
Output: kvadratisk letterbox (input_size) uint8 RGB – samme funktion som ved inferens.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from chseed.config import Config
from chseed.data.augment import (Assets, composite, degrade, draw_hand, draw_hud, elastic, occlude_texture,
                                 photometric, shade_layer)
from chseed.data.fp_render import GunModel, face_homography, render_gun, sample_camera
from chseed.data.parts import load_parts
from chseed.data.refs import RefBank
from chseed.io import expand_box, letterbox

MODES = ("first_person", "inspect", "part_crop")
WORK_MAX = 2.0  # crop nedskaleres til højst WORK_MAX·input_size før degradering (hastighed)


class SyntheticGenerator:
    def __init__(self, cfg: Config, hard: bool = False, mode_probs: dict | None = None):
        self.cfg = cfg
        self.size = cfg.model.input_size
        self.hard = hard
        self.raw = False  # True: returnér degraderet crop uden letterbox (samme RNG-forbrug)
        self.bank = RefBank(cfg.artifacts / "refs")
        self.seeds = self.bank.seeds
        self.parts, self.geometry = load_parts(cfg.resolve(cfg.data.parts))
        self.model = GunModel(self.parts, self.geometry, {v: self.bank.masks(v)[0] for v in ("front", "back", "top")})
        self.assets = Assets(cfg.resolve(cfg.data.backgrounds_dir), cfg.resolve(cfg.data.stickers_dir))
        probs = dict(mode_probs or cfg.augment.mode_probs)
        self.modes = [m for m in MODES if probs.get(m, 0) > 0]
        p = np.array([probs[m] for m in self.modes], np.float64)
        self.mode_p = p / p.sum()
        occ = cfg.augment.occlusion
        f = 1.5 if hard else 1.0
        self.p_hand_fp, self.p_hand = min(1, occ.hand_prob_fp * f), min(1, 0.15 * f)
        self.p_hud_fp, self.p_hud = min(1, occ.hud_prob_fp * f), min(1, 0.2 * f)

    # ------------------------------------------------------------------ helpers
    def texture(self, view: str, seed: int, rng: np.random.Generator) -> np.ndarray:
        tex = self.bank.rgba(view, seed).astype(np.float32)
        tex[..., 3] /= 255.0
        info = self.bank.masks(view)[1]
        return occlude_texture(tex, self.parts[view], info, rng, self.cfg.augment.occlusion, self.assets, self.hard)

    def _finish(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        h, w = img.shape[:2]
        cap = WORK_MAX * self.size
        if max(h, w) > cap:
            import cv2
            s = cap / max(h, w)
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        out = degrade(img, rng)
        return out if self.raw else letterbox(out, self.size)

    # -------------------------------------------------------------- tilstande
    def sample(self, seed: int, rng: np.random.Generator, mode: str | None = None) -> tuple[np.ndarray, dict]:
        mode = mode or self.modes[rng.choice(len(self.modes), p=self.mode_p)]
        if mode == "first_person":
            return self.first_person(seed, rng)
        return self.planar(seed, rng, part_crop=(mode == "part_crop"))

    def first_person(self, seed: int, rng: np.random.Generator, full_screen: bool = False) -> tuple[np.ndarray, dict]:
        """full_screen=True: returnér hele skærmen (ikke beskåret/letterboxet) + sand våben-bbox
        (bruges til at måle detektorens hit-rate)."""
        fp = self.cfg.augment.first_person
        aspect = [16 / 9, 4 / 3, 1.0][rng.integers(3)]
        long = int(rng.integers(720, 1601))
        W, H = long, int(round(long / aspect))
        side = "back" if rng.random() < fp.alt_side_prob else "front"
        hidden = "back" if side == "front" else "front"
        tex = {side: self.texture(side, seed, rng), "top": self.texture("top", seed, rng),
               hidden: self.bank.rgba(hidden, seed)}  # skjult side cull'es
        light = rng.normal(size=3)
        light[2] = abs(light[2]) + 0.5
        light /= np.linalg.norm(light)

        def shade(r, cam):
            f = r.face
            lam = 0.5 + 0.7 * max(0.0, float(np.dot(f.normal, light)))
            Hm = face_homography(f, cam)
            uc, vc = (f.u0 + f.u1) / 2, (f.v0 + f.v1) / 2
            p = Hm @ np.array([[uc, uc + 20], [vc, vc], [1, 1]])
            p = p[:2] / p[2]
            centre = f.O + uc * f.eU + vc * f.eV
            view = cam.C - centre
            graz = 1 - abs(float(np.dot(f.normal, view / np.linalg.norm(view))))
            return shade_layer(r.rgba, rng, lam, p[:, 1] - p[:, 0], graz)

        for _ in range(6):
            cam = sample_camera(self.model, fp, rng, (W, H), side=side)
            faces, layer = render_gun(self.model, tex, cam, shade=shade)
            if (layer[..., 3] > 0.5).sum() > 0.02 * W * H:
                break
        ys, xs = np.nonzero(layer[..., 3] > 0.3)
        if len(xs) == 0:  # ekstremt usandsynligt – fald tilbage til inspect
            return self.planar(seed, rng, part_crop=False)
        gt = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        if full_screen:
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0, y0, x1, y1 = expand_box(gt, rng.uniform(0, 0.15), W, H)
        lay = layer[y0:y1, x0:x1]
        img = composite(self.assets.background(rng, x1 - x0, y1 - y0), lay, rng)
        if rng.random() < self.p_hand:
            hg = self.model.segment("handguard")
            fx = 0.5 * (hg.fx0 + hg.fx1)
            sgn = 1 if side == "front" else -1
            pts = np.array([[-fx, sgn * hg.half_w, -60.0], [-fx, sgn * hg.half_w, -130.0]])
            pc = cam.to_cam(pts)
            if (pc[:, 2] > 5).all():
                a, b = cam.project(pc)
                draw_hand(img, rng, (a[0] - x0, b[1] - y0), 0.8 * float(np.linalg.norm(b - a)))
        img = photometric(img, rng, self.cfg.augment.color)
        if rng.random() < self.p_hud:
            screen = np.zeros((H, W, 3), np.float32)
            screen[y0:y1, x0:x1] = img
            draw_hud(screen, rng)
            img = screen[y0:y1, x0:x1]
        meta = {"mode": "first_person", "side": side, "crop": [x0, y0, x1, y1], "screen": [W, H], "gt_box": gt}
        if full_screen:
            return degrade(img, rng), meta
        return self._finish(img, rng), meta

    def planar(self, seed: int, rng: np.random.Generator, part_crop: bool) -> tuple[np.ndarray, dict]:
        import cv2
        view = ["front", "back", "top"][rng.choice(3, p=[0.4, 0.4, 0.2])]
        tex = self.texture(view, seed, rng)
        if rng.random() < 0.5:
            tex = elastic(tex, rng, rng.uniform(0.5, 3.0))
        vp = self.parts[view]
        fg = self.bank.masks(view)[0]
        ys, xs = np.nonzero(fg)
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        if part_crop:
            cands = [p for n, p in vp.parts.items() if p.informative and n not in ("stattrak_zone", "buttplate")]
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
        S = self.size * rng.uniform(0.5, 1.3) * 1.5
        s = S / max(wx1 - wx0, wy1 - wy0)
        th = np.deg2rad(rng.uniform(-25, 25))
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        c = src.mean(0)
        dst = ((src - c) * s) @ Rm.T
        j = rng.uniform(0, 0.25) * S
        dst += rng.uniform(-j, j, dst.shape)
        dst -= dst.min(0)
        m = rng.uniform(0.03, 0.15) * S
        dst += m
        cw, ch = int(dst[:, 0].max() + m), int(dst[:, 1].max() + m)
        Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        layer = cv2.warpPerspective(tex, Hm, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        layer = shade_layer(layer, rng, rng.uniform(0.5, 1.2), rng.normal(size=2), rng.uniform(0, 1))
        img = composite(self.assets.background(rng, cw, ch), layer, rng)
        if rng.random() < self.p_hand:
            hg = vp.parts.get("handguard_wood") or vp.parts.get("handguard_top")
            if hg is not None:
                hx0, hy0, hx1, hy1 = hg.bbox()
                p = cv2.perspectiveTransform(np.float32([[[(hx0 + hx1) / 2, hy1], [(hx0 + hx1) / 2, hy0]]]), Hm)[0]
                if 0 <= p[0, 0] < cw and 0 <= p[0, 1] < ch:
                    draw_hand(img, rng, (float(p[0, 0]), float(p[0, 1])), 0.6 * float(np.linalg.norm(p[0] - p[1])))
        img = photometric(img, rng, self.cfg.augment.color)
        if rng.random() < self.p_hud:
            draw_hud(img, rng)
        return self._finish(img, rng), {"mode": "part_crop" if part_crop else "inspect", "view": view}


class PKBatches(IterableDataset):
    """Uendelig strøm af færdige batches: P seeds × K syntetiske samples (ny augmentation hver gang).

    Hver DataLoader-worker bygger hele batches (brug batch_size=None).
    """

    def __init__(self, cfg: Config, P: int, K: int, base_seed: int, mode_probs: dict | None = None):
        self.cfg, self.P, self.K, self.base_seed, self.mode_probs = cfg, P, K, base_seed, mode_probs
        self.gen: SyntheticGenerator | None = None

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng([self.base_seed, wid])
        if self.gen is None:
            self.gen = SyntheticGenerator(self.cfg, mode_probs=self.mode_probs)
        seeds = np.array(self.gen.seeds)
        while True:
            idx = rng.choice(len(seeds), self.P, replace=False)
            imgs, labels = [], []
            for i in idx:
                for _ in range(self.K):
                    img, _ = self.gen.sample(int(seeds[i]), rng)
                    imgs.append(img)
                    labels.append(int(i))
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
            yield x, torch.tensor(labels, dtype=torch.long)

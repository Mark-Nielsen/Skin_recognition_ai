"""Tegn del-annoteringen oven på en reference → artifacts/audit/parts_overlay_<view>.png.

Ikke-informative pixels (informationsmasken) vises dæmpet, så man kan se, om
delene dækker de rigtige områder.

    python scripts/draw_parts_overlay.py --config configs/default.yaml [--seed 661]
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from chseed.config import load_config
from chseed.data.parts import load_info_mask, load_parts
from chseed.data.refs import list_seeds
from chseed.io import load_rgba

COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (0, 128, 128)]


def draw(rgba: np.ndarray, vp, info: np.ndarray | None, scale: int) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.float32)
    a = rgba[..., 3:4].astype(np.float32) / 255
    img = rgb * a + 255 * (1 - a)
    if info is not None:
        dim = (rgba[..., 3] > 127) & ~info
        img[dim] = img[dim] * 0.35 + 255 * 0.15
    img = cv2.resize(img.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    over = img.copy()
    legend = []
    for i, p in enumerate(vp.parts.values()):
        col = COLORS[i % len(COLORS)]
        polys = [(q * scale).reshape(-1, 1, 2) for q in p.polygons]
        cv2.fillPoly(over, polys, col)
        cv2.polylines(img, polys, True, col, 2, cv2.LINE_AA)
        legend.append((f"{p.name}{'' if p.informative else ' (ikke-inf.)'}", col))
    img = cv2.addWeighted(over, 0.30, img, 0.70, 0)
    pad = np.full((24 * ((len(legend) + 2) // 3) + 8, img.shape[1], 3), 255, np.uint8)
    colw = img.shape[1] // 3
    for i, (txt, col) in enumerate(legend):
        x, y = 8 + (i % 3) * colw, 22 + 24 * (i // 3)
        cv2.rectangle(pad, (x, y - 14), (x + 16, y + 2), col, -1)
        cv2.putText(pad, txt, (x + 24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([img, pad])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=661)
    args = ap.parse_args()
    cfg = load_config(args.config)
    views, _ = load_parts(cfg.resolve(cfg.data.parts))
    root = cfg.resolve(cfg.data.root)
    out = cfg.artifacts / "audit"
    out.mkdir(parents=True, exist_ok=True)
    for v, vp in views.items():
        rgba = load_rgba(list_seeds(root, v)[0][args.seed])
        info_p = out / f"info_mask_{v}.png"
        info = load_info_mask(info_p) if info_p.exists() else None
        img = draw(rgba, vp, info, scale=2 if v == "top" else 1)
        cv2.imwrite(str(out / f"parts_overlay_{v}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"Skrev {out / f'parts_overlay_{v}.png'}")


if __name__ == "__main__":
    main()

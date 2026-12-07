"""Visuel kontrol af den syntetiske generator.

    python scripts/dump_augment_grid.py --n 64 --mode all|first_person|inspect|part_crop [--hard] [--items karambit]

Skriver artifacts/augment/grid_<mode>[_<skins>].png (tilfældige klasser fra de valgte skins). Med --mode first_person skrives desuden
artifacts/augment/fp_vs_real.png: real-test-billederne (beskåret af detektoren, som ved
inferens) ved siden af syntetiske first-person-samples af de samme seeds. Måler samples/s.
"""
from __future__ import annotations

import argparse
import csv
import time

import cv2
import numpy as np

from chseed.config import load_config
from chseed.data.dataset import MODES, SyntheticGenerator, catalog_classes
from chseed.io import letterbox, load_rgb


def tile(imgs: list[np.ndarray], cols: int, t: int) -> np.ndarray:
    imgs = [cv2.resize(i, (t, t), interpolation=cv2.INTER_AREA) for i in imgs]
    while len(imgs) % cols:
        imgs.append(np.full((t, t, 3), 255, np.uint8))
    return np.vstack([np.hstack(imgs[r:r + cols]) for r in range(0, len(imgs), cols)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--mode", default="all", choices=["all", *MODES])
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--items", nargs="+", default=None, help="kun disse skin-id'er (standard: alle)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gen = SyntheticGenerator(cfg, hard=args.hard)
    rng = np.random.default_rng(args.rng)
    out = cfg.artifacts / "augment"
    out.mkdir(parents=True, exist_ok=True)
    mode = None if args.mode == "all" else args.mode
    classes = [c for c in catalog_classes(cfg) if args.items is None or c[0] in args.items]
    for it in {c[0] for c in classes}:
        gen.ctx(it)  # load før tidtagning
    imgs, t0 = [], time.perf_counter()
    for _ in range(args.n):
        it, seed = classes[rng.integers(len(classes))]
        img, _ = gen.sample(it, seed, rng, mode)
        imgs.append(img)
    dt = time.perf_counter() - t0
    print(f"{args.n} samples ({args.mode}) på {dt:.1f} s = {args.n / dt:.1f} samples/s (1 proces)")
    suffix = ("_hard" if args.hard else "") + ("_" + "_".join(args.items) if args.items else "")
    cv2.imwrite(str(out / f"grid_{args.mode}{suffix}.png"), cv2.cvtColor(tile(imgs, 8, 224), cv2.COLOR_RGB2BGR))

    if args.mode == "first_person" and not args.items:
        rt = cfg.resolve(cfg.data.real_test_dir)
        with open(rt / "labels.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        from chseed.retrieval.detect import WeaponDetector, query_crop
        det = WeaponDetector(cfg.detector, "cpu") if cfg.detector.enabled else None
        lines = []
        for r in rows:  # real-billedet beskæres som ved inferens (detektor → letterbox)
            crop, _ = query_crop(load_rgb(rt / "images" / r["filename"]), det)
            real = letterbox(crop, cfg.model.input_size)
            syn = [gen.sample(r.get("item") or "ak-47", int(r["seed"]), rng, "first_person")[0] for _ in range(5)]
            lines.append(tile([real, *syn], 6, 300))
        cv2.imwrite(str(out / "fp_vs_real.png"), cv2.cvtColor(np.vstack(lines), cv2.COLOR_RGB2BGR))
    print(f"Skrev {out}")


if __name__ == "__main__":
    main()

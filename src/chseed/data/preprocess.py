"""Fase 1 – preprocessing af referencer.

For hvert (seed, view): load RGBA, registrér til view-templaten hvis IoU < iou_min,
gem `artifacts/refs/<view>/seed_<N>.png` (RGBA, uændret geometri – ingen crop,
så koordinaterne i parts.yaml gælder). Informations- og forgrundsmasker kopieres
fra audit'en til `artifacts/refs/`. Desuden skrives `stack_<view>.npy` (N×H×W×4)
i samme seed-rækkefølge som meta.json, til memory-mapping i generatoren.
"""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from chseed.config import Config, load_config
from chseed.data.parts import load_info_mask
from chseed.data.refs import list_seeds
from chseed.io import load_rgba


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def register_to_template(rgba: np.ndarray, template: np.ndarray, thr: int) -> np.ndarray:
    """Affin ECC-registrering af alpha mod template-masken; warp hele RGBA-billedet."""
    src = (rgba[..., 3] > thr).astype(np.float32)
    dst = template.astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    _, warp = cv2.findTransformECC(dst, src, warp, cv2.MOTION_AFFINE, crit, None, 5)
    h, w = template.shape
    return cv2.warpAffine(rgba, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def preprocess_view(cfg: Config, view: str, out: Path) -> dict:
    root = cfg.resolve(cfg.data.root)
    audit = cfg.artifacts / "audit"
    template = load_info_mask(audit / f"fg_mask_{view}.png")
    info = load_info_mask(audit / f"info_mask_{view}.png")
    thr = cfg.audit.mask_alpha_threshold
    seeds, _ = list_seeds(root, view)
    (out / view).mkdir(parents=True, exist_ok=True)

    def one(seed: int) -> dict:
        rgba = load_rgba(seeds[seed])
        if rgba.shape[:2] != template.shape:
            raise RuntimeError(f"{view}/seed_{seed}: størrelse {rgba.shape[1::-1]} ≠ template {template.shape[::-1]}")
        m = rgba[..., 3] > thr
        if not m.any():
            raise RuntimeError(f"{view}/seed_{seed}: tom maske")
        rec = {"iou": round(iou(m, template), 5), "registered": False}
        if rec["iou"] < cfg.audit.iou_min:
            rgba = register_to_template(rgba, template, thr)
            rec.update(registered=True, iou_after=round(iou(rgba[..., 3] > thr, template), 5))
            if rec["iou_after"] < cfg.audit.iou_min:
                raise RuntimeError(f"{view}/seed_{seed}: IoU {rec['iou_after']} efter registrering")
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        cv2.imwrite(str(out / view / f"seed_{seed}.png"), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        return rec

    with ThreadPoolExecutor() as ex:
        recs = dict(zip(seeds, ex.map(one, seeds)))
    # Memory-mappet stak til den syntetiske generator (deles mellem DataLoader-workers)
    h, w = template.shape
    stack = np.lib.format.open_memmap(out / f"stack_{view}.npy", mode="w+", dtype=np.uint8, shape=(len(seeds), h, w, 4))
    for i, s in enumerate(seeds):
        stack[i] = cv2.cvtColor(cv2.imread(str(out / view / f"seed_{s}.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    stack.flush()
    del stack
    shutil.copyfile(audit / f"info_mask_{view}.png", out / f"info_mask_{view}.png")
    shutil.copyfile(audit / f"fg_mask_{view}.png", out / f"fg_mask_{view}.png")
    reg = {s: r for s, r in recs.items() if r["registered"]}
    return {
        "size": [template.shape[1], template.shape[0]],
        "n": len(recs),
        "seeds": list(recs),
        "iou_min": min(r["iou"] for r in recs.values()),
        "registered": reg,
        "informative_frac": round(float(info.sum() / template.sum()), 4),
    }


def run(cfg: Config) -> dict:
    out = cfg.artifacts / "refs"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"source": str(cfg.resolve(cfg.data.root)), "views": {}}
    for v in cfg.data.views:
        print(f"[preprocess] {v} ...", flush=True)
        meta["views"][v] = preprocess_view(cfg, v, out)
    seed_sets = [set(m["seeds"]) for m in meta["views"].values()]
    meta["seeds"] = sorted(set.intersection(*seed_sets))
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for v, m in meta["views"].items():
        print(f"[preprocess] {v}: {m['n']} refs, min IoU {m['iou_min']}, registreret {len(m['registered'])}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Fase 1: preprocessing af referencebilleder")
    ap.add_argument("--config", default="configs/default.yaml")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()

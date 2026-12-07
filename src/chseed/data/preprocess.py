"""Fase 1 – preprocessing af referencer (pr. skin i kataloget).

For hvert skin og view: load RGBA, registrér til view-templaten hvis IoU < iou_min, og skriv
`artifacts/refs/<skin>/stack_<view>.npy` (N×H×W×4 uint8, samme seed-rækkefølge som meta.json)
til memory-mapping i generatoren. Geometrien ændres ikke (ingen crop), så del-koordinaterne gælder.

Desuden pr. skin:
  meta.json              views, seeds pr. view, sprungne filer
  fg_mask_<view>.png     forgrund, info_mask_<view>.png informative pixels (fra audit)
  parts.yaml             del-annotering: håndlavet (items.yaml: parts) eller automatisk
                         (bånd langs våbnets længde over de informative pixels) + geometri
  <view>/seed_<N>.webp   nedskaleret visningskopi til hjemmesiden

En seed er en klasse, hvis den findes i alle sideviews (Front/Back); Top er valgfri pr. seed
(enkelte Top-renders har afvigende størrelse og springes over).
"""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from chseed.config import Config, load_config
from chseed.data.parts import geometry_from_audit, load_info_mask, mask_to_polygons
from chseed.data.refs import list_seeds
from chseed.io import load_rgba

REQUIRED_VIEWS = ("front", "back")
DISPLAY_MAX_SIDE = 900
GEOMETRY_MIN_STRONG = 100   # stærke Top→Front-korrespondancer, før kassemodellen bruges
GEOMETRY_MAX_RESID = 5.0    # px median-residual i den lineære x-afbildning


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


def save_display(rgba: np.ndarray, path: Path) -> None:
    im = Image.fromarray(rgba, "RGBA")
    s = DISPLAY_MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.LANCZOS)
    im.save(path, "WEBP", quality=88, method=4)


def preprocess_view(cfg: Config, root: Path, audit: Path, view: str, out: Path) -> dict:
    template = load_info_mask(audit / f"fg_mask_{view}.png")
    info = load_info_mask(audit / f"info_mask_{view}.png")
    thr = cfg.audit.mask_alpha_threshold
    files, _ = list_seeds(root, view)
    (out / view).mkdir(parents=True, exist_ok=True)
    h, w = template.shape

    def one(seed: int) -> tuple[np.ndarray | None, dict]:
        try:
            rgba = load_rgba(files[seed])
        except Exception as e:
            return None, {"skipped": f"ulæselig: {e!r}"}
        if rgba.shape[:2] != template.shape:
            return None, {"skipped": f"størrelse {rgba.shape[1]}×{rgba.shape[0]} ≠ template {w}×{h}"}
        m = rgba[..., 3] > thr
        if not m.any():
            return None, {"skipped": "tom maske"}
        rec = {"iou": round(iou(m, template), 5), "registered": False}
        if rec["iou"] < cfg.audit.iou_min:
            try:
                rgba = register_to_template(rgba, template, thr)
            except cv2.error as e:
                return None, {**rec, "skipped": f"registrering fejlede: {e}"}
            rec.update(registered=True, iou_after=round(iou(rgba[..., 3] > thr, template), 5))
            if rec["iou_after"] < cfg.audit.iou_min:
                return None, {**rec, "skipped": f"IoU {rec['iou_after']} efter registrering"}
        save_display(rgba, out / view / f"seed_{seed}.webp")
        return rgba, rec

    with ThreadPoolExecutor() as ex:
        results = dict(zip(files, ex.map(one, files)))
    kept = [s for s, (a, _) in results.items() if a is not None]
    stack = np.lib.format.open_memmap(out / f"stack_{view}.npy", mode="w+", dtype=np.uint8, shape=(len(kept), h, w, 4))
    for i, s in enumerate(kept):
        stack[i] = results[s][0]
    stack.flush()
    del stack
    shutil.copyfile(audit / f"info_mask_{view}.png", out / f"info_mask_{view}.png")
    shutil.copyfile(audit / f"fg_mask_{view}.png", out / f"fg_mask_{view}.png")
    recs = {s: r for s, (_, r) in results.items()}
    return {
        "size": [w, h],
        "n": len(kept),
        "seeds": kept,
        "iou_min": min((recs[s]["iou"] for s in kept), default=None),
        "registered": {s: r for s, r in recs.items() if r.get("registered")},
        "skipped": {s: r["skipped"] for s, r in recs.items() if "skipped" in r},
        "informative_frac": round(float(info.sum() / max(template.sum(), 1)), 4),
    }


# ------------------------------------------------------------------ automatiske dele
def auto_view_parts(fg: np.ndarray, info: np.ndarray, stattrak: bool) -> dict:
    """Del et view i 3–6 bånd langs x med lige mange informative pixels i hvert.

    Hver del er de (lukkede) informative pixels i båndet. Til stickers, random erasing og
    part_crop-vinduer – samme rolle som de håndlavede AK-47-dele.
    """
    h, w = fg.shape
    closed = cv2.morphologyEx(info.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool) & fg
    ys, xs = np.nonzero(closed)
    if len(xs) < 100:
        closed, (ys, xs) = fg, np.nonzero(fg)
    iw, ih = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    n = int(np.clip(round(2 * iw / max(ih, 1)), 3, 6))
    cuts = np.quantile(xs, np.linspace(0, 1, n + 1))
    cuts[0], cuts[-1] = xs.min(), xs.max() + 1
    parts = {}
    for k in range(n):
        band = np.zeros_like(closed)
        band[:, int(cuts[k]):int(np.ceil(cuts[k + 1]))] = True
        polys = mask_to_polygons(closed & band)
        if not polys:
            continue
        raster = np.zeros((h, w), np.uint8)
        cv2.fillPoly(raster, [p.reshape(-1, 1, 2) for p in polys], 1)
        frac = float((raster.astype(bool) & info).sum() / max(raster.sum(), 1))
        parts[f"band_{k}"] = {"informative": True, "info_frac": round(frac, 3), "polygons": [p.tolist() for p in polys]}
    if stattrak:  # lille felt midt på det informative område (StatTrak-modulets omtrentlige plads)
        cx, cy = int(np.median(xs)), int(np.median(ys))
        zw, zh = max(8, int(0.12 * iw)), max(4, int(0.05 * iw))
        x0, y0 = int(np.clip(cx - zw // 2, 0, w - zw)), int(np.clip(cy - zh // 2, 0, h - zh))
        parts["stattrak_zone"] = {"informative": False, "info_frac": None,
                                  "polygons": [[[x0, y0], [x0 + zw, y0], [x0 + zw, y0 + zh], [x0, y0 + zh]]]}
    return {"size": [w, h], "parts": parts}


def _dump_parts(path: Path, data: dict, header: str) -> None:
    class Dumper(yaml.SafeDumper):
        pass

    def repr_list(d, x):  # punkter og polygoner i flow-stil
        flow = bool(x) and (isinstance(x[0], int) or (isinstance(x[0], list) and bool(x[0]) and isinstance(x[0][0], int)))
        return d.represent_sequence("tag:yaml.org,2002:seq", x, flow_style=flow)

    Dumper.add_representer(list, repr_list)
    path.write_text(header + yaml.dump(data, Dumper=Dumper, sort_keys=False, width=1 << 16), encoding="utf-8")


def write_parts(cfg: Config, item_id: str, views: list[str], audit: Path, out: Path) -> dict:
    it, kind = cfg.items.item(item_id), cfg.items.kind(item_id)
    if it.parts is not None:
        shutil.copyfile(cfg.resolve(it.parts), out / "parts.yaml")
        return {"source": str(it.parts), "geometry": True}
    data = {"views": {v: auto_view_parts(load_info_mask(audit / f"fg_mask_{v}.png"),
                                         load_info_mask(audit / f"info_mask_{v}.png"),
                                         kind.stattrak and v != "top") for v in views}}
    rep = json.loads((audit / "report.json").read_text(encoding="utf-8"))
    g = rep.get("geometry")
    ok = bool(g) and all("x_slope" in g[k] and g[k]["n_strong"] >= GEOMETRY_MIN_STRONG
                         and g[k]["x_resid_px"] <= GEOMETRY_MAX_RESID for k in ("top_to_front", "back_to_front"))
    if ok:
        data["geometry"] = geometry_from_audit(g)
    _dump_parts(out / "parts.yaml", data,
                f"# Automatisk del-annotering for {item_id} (chseed-preprocess). Bånd langs x over de informative\n"
                "# pixels; geometry (hvis til stede) er målt i audit'en og bruges af first-person-kassemodellen.\n")
    return {"source": "auto", "geometry": ok}


def preprocess_item(cfg: Config, item_id: str) -> dict:
    from chseed.data.audit import present_views

    it = cfg.items.item(item_id)
    root = cfg.resolve(cfg.data.root) / it.folder
    audit = cfg.artifacts / "audit" / item_id
    if not (audit / "report.json").exists():
        raise FileNotFoundError(f"{audit / 'report.json'} mangler – kør chseed-audit først")
    out = cfg.artifacts / "refs" / item_id
    out.mkdir(parents=True, exist_ok=True)
    views = present_views(root)
    missing = [v for v in REQUIRED_VIEWS if v not in views]
    if missing:
        raise RuntimeError(f"{item_id}: mangler views {missing}")
    meta = {"item": item_id, "name": cfg.items.display_name(item_id), "kind": it.kind,
            "source": str(root), "views": {}}
    for v in views:
        print(f"[preprocess] {item_id}/{v} ...", flush=True)
        meta["views"][v] = preprocess_view(cfg, root, audit, v, out)
    meta["seeds"] = sorted(set.intersection(*(set(meta["views"][v]["seeds"]) for v in REQUIRED_VIEWS)))
    meta["parts"] = write_parts(cfg, item_id, views, audit, out)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for v, m in meta["views"].items():
        print(f"[preprocess] {item_id}/{v}: {m['n']} refs, min IoU {m['iou_min']}, registreret "
              f"{len(m['registered'])}, sprunget over {len(m['skipped'])}")
    return meta


def run(cfg: Config, item_ids: list[str] | None = None) -> dict:
    ids = item_ids or [i.id for i in cfg.items.items]
    return {i: preprocess_item(cfg, i) for i in ids}


def main() -> None:
    ap = argparse.ArgumentParser(description="Fase 1: preprocessing af referencebilleder")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--items", nargs="+", default=None, help="kun disse skin-id'er (standard: alle)")
    args = ap.parse_args()
    run(load_config(args.config), args.items)


if __name__ == "__main__":
    main()

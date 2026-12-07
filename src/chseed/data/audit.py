"""Fase 0 – data-audit af referencebillederne (pr. skin i kataloget).

Output i `artifacts/audit/<skin-id>/` (oversigt i `artifacts/audit/summary.md`):
  report.md / report.json       tal og konklusioner
  fg_mask_<view>.png            template-maske (median af alpha > 127 over seeds)
  info_mask_<view>.png          informationsmaske (255 = pixel varierer mellem seeds)
  info_heatmap_<view>.png       per-pixel RGB-std over seeds
  contact_<view>.png            kontaktark med tilfældige seeds
  top_link.png                  hvilke Top-pixels der hænger sammen med Back/Front
  examples.png                  real-test-billeder ved siden af korrekte referencer

Geometrien mellem views (Top ↔ Back/Front) bestemmes uden antagelser: for hver
pixel tages en farve-feature (B − R, dvs. blå vs. guld) over alle seeds. Viser
to pixels i forskellige views samme (eller nabo-)punkt på våbnet, er deres
features stærkt korrelerede over de ~1000 seeds. Det giver en tæt
korrespondance, hvorfra spejling, tilstødende kant og skala kan aflæses.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from chseed.config import Config, load_config
from chseed.data.refs import list_seeds
from chseed.io import load_rgb, open_image

CORR_DOWNSAMPLE = 4      # features beregnes på 4×4-blokke
CORR_STRONG = 0.8        # korrelation over denne regnes som "samme sted på våbnet"


def _read(path: Path) -> tuple[np.ndarray | None, dict]:
    raw = path.read_bytes()
    info = {"md5": hashlib.md5(raw).hexdigest()}
    try:
        im = open_image(raw)
        info.update(format=im.format, mode=im.mode, size=im.size)
        return np.asarray(im.convert("RGBA")), info
    except Exception as e:  # ulæselig fil registreres, audit fortsætter
        info["error"] = repr(e)
        return None, info


def _block_mean(a: np.ndarray, f: int) -> np.ndarray:
    h, w = a.shape[0] // f, a.shape[1] // f
    return a[: h * f, : w * f].reshape(h, f, w, f, *a.shape[2:]).mean((1, 3))


def audit_view(root: Path, view: str, cfg: Config, out: Path) -> tuple[dict, dict]:
    """Audit ét view. Returnerer (rapport-dict, korrelations-features)."""
    acfg = cfg.audit
    seeds, unmatched = list_seeds(root, view)
    rep: dict = {"n_files": len(seeds), "unmatched_files": unmatched}
    if not seeds:
        raise RuntimeError(f"Ingen seed_<N>.webp-filer i view '{view}'")

    keys = list(seeds)
    with ThreadPoolExecutor() as ex:
        loaded = list(ex.map(lambda s: _read(seeds[s]), keys))

    unreadable = [s for s, (a, i) in zip(keys, loaded) if a is None]
    kinds = Counter((i["format"], i["mode"], tuple(i["size"])) for a, i in loaded if a is not None)
    (fmt, mode, size), _ = kinds.most_common(1)[0]
    odd_size = [s for s, (a, i) in zip(keys, loaded) if a is not None and tuple(i["size"]) != size]
    md5s = Counter(i["md5"] for _, i in loaded)
    dups = [[s for s, (_, i) in zip(keys, loaded) if i["md5"] == h] for h, c in md5s.items() if c > 1]
    rep.update(
        formats={f"{k[0]} {k[1]} {k[2][0]}x{k[2][1]}": v for k, v in kinds.items()},
        all_rgba_same_size=len(kinds) == 1 and mode == "RGBA",
        size=list(size), unreadable=unreadable, odd_size=odd_size, duplicate_groups=dups,
    )

    ok = [(s, a) for s, (a, i) in zip(keys, loaded) if a is not None and tuple(i["size"]) == size]
    del loaded
    w, h = size
    n = len(ok)
    mask_count = np.zeros((h, w), np.int32)
    rgb_sum = np.zeros((h, w, 3), np.float64)
    rgb_sq = np.zeros((h, w, 3), np.float64)
    masks = np.zeros((n, h, w), bool)
    semi = 0.0
    hc, wc = h // CORR_DOWNSAMPLE, w // CORR_DOWNSAMPLE
    feat = np.empty((n, hc, wc), np.float32)
    for k, (_, a) in enumerate(ok):
        alpha = a[..., 3]
        masks[k] = alpha > acfg.mask_alpha_threshold
        mask_count += masks[k]
        semi += ((alpha > 0) & (alpha < 255)).mean()
        rgb = a[..., :3].astype(np.float64)
        rgb_sum += rgb
        rgb_sq += rgb * rgb
        feat[k] = _block_mean(rgb[..., 2] - rgb[..., 0], CORR_DOWNSAMPLE)

    template = mask_count > n / 2                      # median af binære masker
    inter = (masks & template).sum((1, 2))
    union = (masks | template).sum((1, 2))
    iou = inter / np.maximum(union, 1)
    low = [int(ok[k][0]) for k in np.nonzero(iou < acfg.iou_min)[0]]
    var = rgb_sq / n - (rgb_sum / n) ** 2
    std = np.sqrt(np.clip(var, 0, None).mean(-1))
    std[~template] = 0
    info = (std > acfg.info_std_threshold) & template

    rep.update(
        n_ok=n,
        foreground_frac=round(float(template.mean()), 4),
        semi_transparent_frac=round(semi / n, 4),
        iou_min=round(float(iou.min()), 5), iou_mean=round(float(iou.mean()), 5),
        iou_below_threshold=low,
        info_std_threshold=acfg.info_std_threshold,
        informative_frac_of_foreground=round(float(info.sum() / template.sum()), 4),
        std_percentiles_in_mask={p: round(float(v), 1) for p, v in
                                 zip([5, 25, 50, 75, 95], np.percentile(std[template], [5, 25, 50, 75, 95]))},
    )

    cv2.imwrite(str(out / f"fg_mask_{view}.png"), template.astype(np.uint8) * 255)
    cv2.imwrite(str(out / f"info_mask_{view}.png"), info.astype(np.uint8) * 255)
    heat = cv2.applyColorMap(np.clip(std / 50 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat[~template] = 255
    cv2.imwrite(str(out / f"info_heatmap_{view}.png"), heat)
    _contact_sheet(ok, view, cfg, out / f"contact_{view}.png")

    # Korrelations-features: kun blokke der er fuldt informative
    blk = _block_mean(info.astype(np.float32), CORR_DOWNSAMPLE) >= 0.99
    ys, xs = np.nonzero(blk)
    X = feat[:, ys, xs]
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return rep, {"X": X, "ys": ys * CORR_DOWNSAMPLE, "xs": xs * CORR_DOWNSAMPLE,
                 "seeds": [s for s, _ in ok], "size": size}


def _contact_sheet(ok: list[tuple[int, np.ndarray]], view: str, cfg: Config, path: Path) -> None:
    rng = np.random.default_rng(cfg.audit.seed)
    idx = sorted(rng.choice(len(ok), size=min(cfg.audit.contact_sheet_n, len(ok)), replace=False))
    w, h = ok[0][1].shape[1], ok[0][1].shape[0]
    cols = max(1, min(8, round(2400 / max(w, 1))))
    tiles = []
    for i in idx:
        s, a = ok[i]
        im = Image.fromarray(a)
        im = im.resize((im.width // 2, im.height // 2), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (im.width, im.height + 22), (235, 235, 235, 255))
        canvas.alpha_composite(im, (0, 22))
        t = np.array(canvas.convert("RGB"))
        cv2.putText(t, f"seed {s}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    if rows and rows[-1].shape[1] < rows[0].shape[1]:
        pad = rows[0].shape[1] - rows[-1].shape[1]
        rows[-1] = np.pad(rows[-1], ((0, 0), (0, pad), (0, 0)), constant_values=255)
    Image.fromarray(np.vstack(rows)).save(path)


def _robust_linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """y ≈ a·x + b med én runde outlier-fjernelse (3·MAD). Returnerer (a, b, median-residual)."""
    a, b = np.polyfit(x, y, 1)
    r = np.abs(y - (a * x + b))
    keep = r <= 3 * max(np.median(r), 1.0)
    a, b = np.polyfit(x[keep], y[keep], 1)
    return float(a), float(b), float(np.median(np.abs(y[keep] - (a * x[keep] + b))))


def link_views(src: dict, dst: dict) -> dict:
    """Tæt korrespondance src→dst via korrelation over seeds."""
    if src["seeds"] != dst["seeds"]:
        common = sorted(set(src["seeds"]) & set(dst["seeds"]))
        si = [src["seeds"].index(s) for s in common]
        di = [dst["seeds"].index(s) for s in common]
        A, B = src["X"][si], dst["X"][di]
    else:
        A, B = src["X"], dst["X"]
    C = A.T @ B / A.shape[0]
    best, arg = C.max(1), C.argmax(1)
    strong = best > CORR_STRONG
    res = {"best": best, "dst_x": dst["xs"][arg], "dst_y": dst["ys"][arg],
           "strong_frac": round(float(strong.mean()), 4), "n_strong": int(strong.sum())}
    if strong.sum() >= 10:
        a, b, r = _robust_linfit(src["xs"][strong].astype(float), dst["xs"][arg][strong].astype(float))
        res.update(x_slope=round(a, 4), x_offset=round(b, 1), x_resid_px=round(r, 1), mirrored=a < 0)
    return res


def analyse_geometry(feats: dict, out: Path) -> dict:
    """Fase 0 punkt 6: Top ↔ Back/Front samt Back ↔ Front."""
    top, back, front = feats["top"], feats["back"], feats["front"]
    tb, tf, bf = link_views(top, back), link_views(top, front), link_views(back, front)

    # Hvilken lang kant af Top støder op til hvilket side-view?
    ys = top["ys"]
    rows = []
    for y in np.unique(ys):
        sel = ys == y
        rows.append({"top_y": int(y), "n": int(sel.sum()),
                     "corr_back": round(float(tb["best"][sel].mean()), 3),
                     "corr_front": round(float(tf["best"][sel].mean()), 3)})
    back_wins = tb["best"] > tf["best"]
    y_back = float(ys[back_wins & (tb["best"] > CORR_STRONG)].mean())
    y_front = float(ys[~back_wins & (tf["best"] > CORR_STRONG)].mean())
    back_edge = "upper" if y_back < y_front else "lower"

    # Figur: Top-template farvet efter hvilket view hver pixel hænger sammen med
    w, h = top["size"]
    img = np.full((h, w, 3), 235, np.uint8)
    f = CORR_DOWNSAMPLE
    for x, y, cb, cf in zip(top["xs"], top["ys"], tb["best"], tf["best"]):
        if max(cb, cf) <= CORR_STRONG:
            col = (160, 160, 160)
        else:
            col = (40, 40, 220) if cb >= cf else (220, 120, 30)  # BGR: rød=Back, blå=Front
        img[y:y + f, x:x + f] = col
    img = cv2.resize(img, (w, h * 3), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, "rod = haenger sammen med Back, blaa = Front, graa = ingen staerk match",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "top_link.png"), img)

    def strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in ("best", "dst_x", "dst_y")}

    return {
        "method": "per-pixel korrelation af (B-R) over alle seeds, 4x4-blokke, stærk = r > 0.8",
        "top_to_back": strip(tb), "top_to_front": strip(tf), "back_to_front": strip(bf),
        "top_edge_adjacent_to_back": back_edge,
        "top_edge_adjacent_to_front": "lower" if back_edge == "upper" else "upper",
        "mean_top_y_back_matches": round(y_back, 1), "mean_top_y_front_matches": round(y_front, 1),
        "top_rows": rows,
    }


def make_examples(cfg: Config, item_id: str, root: Path, views: list[str], out: Path) -> list[dict]:
    """Real-test-billeder af dette skin side om side med de korrekte referencer."""
    rt = cfg.resolve(cfg.data.real_test_dir)
    labels = rt / "labels.csv"
    if not labels.exists():
        return []
    with open(labels, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("item") or "ak-47") == item_id]
    if not rows:
        return []
    panels, meta = [], []
    W = 640
    ref_paths = {v: list_seeds(root, v)[0] for v in views}
    for r in rows:
        q = load_rgb(rt / "images" / r["filename"])
        seed = int(r["seed"])
        refs = []
        for v in views:
            im = open_image(ref_paths[v][seed]).convert("RGBA")
            im = im.resize((W, round(im.height * W / im.width)), Image.Resampling.LANCZOS)
            c = Image.new("RGBA", im.size, (255, 255, 255, 255))
            c.alpha_composite(im)
            refs.append(np.array(c.convert("RGB")))
        stack = np.vstack(refs)
        qh = stack.shape[0]
        qi = cv2.resize(q, (round(q.shape[1] * qh / q.shape[0]), qh), interpolation=cv2.INTER_AREA)
        panel = np.hstack([qi, np.full((qh, 10, 3), 255, np.uint8), stack])
        head = np.full((30, panel.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{r['filename']}  (seed {seed}, {r['mode']})  |  refs: " + " / ".join(views),
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(np.vstack([head, panel]))
        meta.append({"filename": r["filename"], "seed": seed, "size": [int(q.shape[1]), int(q.shape[0])],
                     "format": open_image(rt / "images" / r["filename"]).format})
    wmax = max(p.shape[1] for p in panels)
    panels = [np.pad(p, ((0, 10), (0, wmax - p.shape[1]), (0, 0)), constant_values=255) for p in panels]
    Image.fromarray(np.vstack(panels)).save(out / "examples.png")
    return meta


def write_markdown(rep: dict, path: Path) -> None:
    L = [f"# Fase 0 – data-audit: {rep['name']}", ""]
    vs = list(rep["views"])
    L += ["## Filer og masker pr. view", "",
          "| | " + " | ".join(vs) + " |", "|---" * (len(vs) + 1) + "|"]
    for key, label in [("n_files", "filer"), ("formats", "format"), ("all_rgba_same_size", "alle RGBA, samme størrelse"),
                       ("unreadable", "ulæselige"), ("duplicate_groups", "dubletter (identisk indhold)"),
                       ("missing_seeds", "manglende seeds"), ("foreground_frac", "forgrund (andel af pixels)"),
                       ("semi_transparent_frac", "semi-transparente pixels"), ("iou_min", "min IoU mod template"),
                       ("iou_below_threshold", "seeds med IoU < 0,99"),
                       ("informative_frac_of_foreground", "informative pixels (andel af forgrund)")]:
        L.append(f"| {label} | " + " | ".join(str(rep["views"][v].get(key)) for v in vs) + " |")
    L += ["", f"Seed-interval (alle views): {rep['seed_range']}. Forventet 0–1000.", ""]
    g = rep.get("geometry")
    if not g:
        L += ["Ingen geometri-analyse (kræver Front, Back og Top samt first_person: box)."]
        if rep.get("real_test"):
            L += ["", "## Real test", ""] + [f"- {m['filename']}: seed {m['seed']}" for m in rep["real_test"]]
        path.write_text("\n".join(L) + "\n", encoding="utf-8")
        return
    L += ["## Geometri Top ↔ Back/Front (punkt 6)", "", f"Metode: {g['method']}.", "",
          f"- Top → Back: spejlet = **{g['top_to_back'].get('mirrored')}**, "
          f"back_x ≈ {g['top_to_back'].get('x_slope')}·top_x + {g['top_to_back'].get('x_offset')} "
          f"(median-residual {g['top_to_back'].get('x_resid_px')} px)",
          f"- Top → Front: spejlet = **{g['top_to_front'].get('mirrored')}**, "
          f"front_x ≈ {g['top_to_front'].get('x_slope')}·top_x + {g['top_to_front'].get('x_offset')} "
          f"(median-residual {g['top_to_front'].get('x_resid_px')} px)",
          f"- Back-siden støder op til Top-strimlens **{g['top_edge_adjacent_to_back']}** kant "
          f"(gns. y for Back-matches {g['mean_top_y_back_matches']} vs Front-matches {g['mean_top_y_front_matches']}).",
          f"- Back ↔ Front: {g['back_to_front']['strong_frac']:.0%} af Back's informative blokke har en stærk "
          f"match i Front (spejlet = {g['back_to_front'].get('mirrored')}) – delt/spejlet UV.", "",
          "| Top y | n | r Back | r Front |", "|---|---|---|---|"]
    L += [f"| {r['top_y']} | {r['n']} | {r['corr_back']} | {r['corr_front']} |" for r in g["top_rows"]]
    if rep.get("real_test"):
        L += ["", "## Real test", ""] + [f"- {m['filename']}: {m['format']} {m['size'][0]}×{m['size'][1]}, seed {m['seed']}"
                                         for m in rep["real_test"]]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def audit_item(cfg: Config, item_id: str) -> dict:
    it = cfg.items.item(item_id)
    root = cfg.resolve(cfg.data.root) / it.folder
    out = cfg.artifacts / "audit" / item_id
    out.mkdir(parents=True, exist_ok=True)
    views = present_views(root)
    rep: dict = {"item": item_id, "name": cfg.items.display_name(item_id), "data_root": str(root), "views": {}}
    feats = {}
    for v in views:
        print(f"[audit] {item_id}/{v} ...", flush=True)
        rep["views"][v], feats[v] = audit_view(root, v, cfg, out)
    all_seeds = sorted(set().union(*(set(f["seeds"]) for f in feats.values())))
    rep["seed_range"] = [all_seeds[0], all_seeds[-1]]
    expected = set(range(all_seeds[0], all_seeds[-1] + 1))
    for v in views:
        rep["views"][v]["missing_seeds"] = sorted(expected - set(feats[v]["seeds"]))
    if {"top", "back", "front"} <= set(feats) and cfg.items.kind(item_id).first_person == "box":
        print(f"[audit] {item_id}: geometri ...", flush=True)
        rep["geometry"] = analyse_geometry(feats, out)
    rep["real_test"] = make_examples(cfg, item_id, root, views, out)
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    write_markdown(rep, out / "report.md")
    return rep


def present_views(root: Path) -> list[str]:
    """De views (front/back/top), der findes som mapper for et skin."""
    if not root.is_dir():
        raise FileNotFoundError(f"Datamappen findes ikke: {root} (hent den med Learning data/Data_scraper.py)")
    names = {d.name.lower() for d in root.iterdir() if d.is_dir()}
    return [v for v in ("front", "back", "top") if v in names]


def run_audit(cfg: Config, item_ids: list[str] | None = None) -> dict:
    ids = item_ids or [i.id for i in cfg.items.items]
    reps = {i: audit_item(cfg, i) for i in ids}
    L = ["# Data-audit – oversigt", "", "| skin | view | filer | størrelse | min IoU | informativ | odd size |",
         "|---|---|---|---|---|---|---|"]
    for i, r in reps.items():
        for v, d in r["views"].items():
            L.append(f"| {i} | {v} | {d['n_files']} | {d['size'][0]}×{d['size'][1]} | {d['iou_min']} | "
                     f"{d['informative_frac_of_foreground']} | {d['odd_size']} |")
        g = r.get("geometry")
        if g:
            L.append(f"| {i} | geometri | Top→Front stærk {g['top_to_front']['strong_frac']:.0%}, "
                     f"Back→Front stærk {g['back_to_front']['strong_frac']:.0%} | | | | |")
    (cfg.artifacts / "audit" / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[audit] færdig: {cfg.artifacts / 'audit'}")
    return reps


def main() -> None:
    ap = argparse.ArgumentParser(description="Fase 0: data-audit af referencebillederne")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--items", nargs="+", default=None, help="kun disse skin-id'er (standard: alle)")
    args = ap.parse_args()
    run_audit(load_config(args.config), args.items)


if __name__ == "__main__":
    main()

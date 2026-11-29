"""Generér draft af configs/parts.yaml (Fase 0).

Hver del defineres her som én eller flere GROVE regioner (håndtegnet ud fra
visuel inspektion af referencerne med koordinatgitter). Den endelige polygon
er konturen af  region ∩ forgrundsmaske  (evt. ∩ / ∖ informationsmaske), så
polygonerne følger silhuetten præcist. Justér regionerne her og kør igen –
eller redigér parts.yaml direkte.

    python scripts/draft_parts.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import yaml

from chseed.config import load_config
from chseed.data.parts import load_info_mask, mask_to_polygons

# (region-polygon, filter)  filter: "all" | "info" (kun informative pixels) | "noninfo"
R = list[tuple[list[tuple[int, int]], str]]


def rect(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# Back: løb mod højre (våbnets højre side, ladehåndtag synligt)
BACK: dict[str, R] = {
    "stock":          [(rect(0, 60, 378, 275), "noninfo")],
    "buttplate":      [(rect(0, 60, 378, 275), "info")],
    "grip":           [(rect(383, 148, 495, 300), "all")],
    "receiver_side":  [([(378, 22), (735, 22), (735, 3), (852, 3), (852, 66), (795, 66), (795, 138),
                         (600, 138), (600, 200), (495, 200), (495, 148), (378, 148)], "all")],
    "magazine":       [([(600, 138), (795, 138), (820, 320), (770, 398), (600, 200)], "all")],
    "handguard_side": [([(852, 3), (1022, 3), (1022, 148), (795, 148), (795, 66), (852, 66)], "info")],
    "handguard_wood": [([(852, 3), (1022, 3), (1022, 148), (795, 148), (795, 66), (852, 66)], "noninfo")],
    "barrel_side":    [(rect(1022, 0, 1346, 150), "all")],
    "stattrak_zone":  [(rect(721, 78, 776, 125), "all")],
}

# Front: løb mod venstre (våbnets venstre side = siden man ser i first-person)
FRONT: dict[str, R] = {
    "barrel_side":    [(rect(0, 0, 338, 140), "all")],
    "handguard_side": [([(338, 0), (497, 0), (497, 66), (578, 66), (578, 148), (338, 148)], "info")],
    "handguard_wood": [([(338, 0), (497, 0), (497, 66), (578, 66), (578, 148), (338, 148)], "noninfo")],
    "receiver_side":  [([(497, 3), (625, 3), (625, 18), (985, 18), (985, 140), (870, 140), (870, 198),
                         (757, 198), (757, 132), (578, 132), (578, 66), (497, 66)], "all")],
    "magazine":       [([(578, 132), (757, 132), (757, 175), (615, 398), (540, 330)], "all")],
    "grip":           [(rect(870, 140, 985, 290), "all")],
    "stock":          [(rect(985, 55, 1349, 255), "noninfo")],
    "buttplate":      [(rect(985, 55, 1349, 255), "info")],
    "stattrak_zone":  [(rect(580, 78, 635, 125), "all")],
}

# Top: løb mod venstre. Øverste kant = Back-siden, nederste kant = Front-siden (målt i audit).
TOP: dict[str, R] = {
    "barrel_top":     [(rect(0, 0, 345, 130), "all")],
    "handguard_top":  [(rect(345, 0, 530, 130), "all")],
    "receiver_top":   [(rect(530, 0, 1115, 130), "info")],
    "stock_top":      [(rect(1015, 0, 1399, 130), "noninfo")],
}

INFORMATIVE_MIN_FRAC = 0.25   # en del er informativ, hvis ≥ 25 % af dens pixels er informative


def build(view: str, regions: dict[str, R], fg: np.ndarray, info: np.ndarray) -> dict:
    h, w = fg.shape
    parts = {}
    for name, regs in regions.items():
        m = np.zeros((h, w), bool)
        for poly, filt in regs:
            r = np.zeros((h, w), np.uint8)
            cv2.fillPoly(r, [np.asarray(poly, np.int32).reshape(-1, 1, 2)], 1)
            sel = r.astype(bool) & fg
            if filt == "info":
                sel &= info
            elif filt == "noninfo":
                sel &= ~info
            m |= sel
        polys = mask_to_polygons(m)
        if not polys:
            raise RuntimeError(f"{view}/{name}: tom del")
        raster = np.zeros((h, w), np.uint8)
        cv2.fillPoly(raster, [p.reshape(-1, 1, 2) for p in polys], 1)
        raster = raster.astype(bool)
        frac = float((raster & info).sum() / raster.sum())
        parts[name] = {
            "informative": bool(frac >= INFORMATIVE_MIN_FRAC),
            "info_frac": round(frac, 3),
            "polygons": [p.tolist() for p in polys],
        }
    return {"size": [w, h], "parts": parts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    audit = cfg.artifacts / "audit"
    rep = json.loads((audit / "report.json").read_text(encoding="utf-8"))
    g = rep["geometry"]
    views = {}
    for view, regions in (("back", BACK), ("front", FRONT), ("top", TOP)):
        fg = load_info_mask(audit / f"fg_mask_{view}.png")
        info = load_info_mask(audit / f"info_mask_{view}.png")
        views[view] = build(view, regions, fg, info)
        for n, p in views[view]["parts"].items():
            print(f"{view:5s} {n:15s} informative={p['informative']!s:5s} info_frac={p['info_frac']:.2f} "
                  f"polygons={len(p['polygons'])}")

    geometry = {
        # Den side, man ser i højrehåndet first-person (bekræftet af brugeren efter Fase 0)
        "first_person_side": "front",
        # front_x ≈ x_slope · back_x + x_offset (målt på delt/spejlet tekstur; y er ~ens)
        "back_to_front": {"x_slope": g["back_to_front"]["x_slope"], "x_offset": g["back_to_front"]["x_offset"]},
        "top": {
            "back_edge": g["top_edge_adjacent_to_back"],
            "front_edge": g["top_edge_adjacent_to_front"],
            # ref_x ≈ x_slope · top_x + x_offset  (negativ slope = Top skal spejles vandret)
            "back": {"mirror_x": g["top_to_back"]["mirrored"], "x_slope": g["top_to_back"]["x_slope"],
                     "x_offset": g["top_to_back"]["x_offset"]},
            "front": {"mirror_x": g["top_to_front"]["mirrored"], "x_slope": g["top_to_front"]["x_slope"],
                      "x_offset": g["top_to_front"]["x_offset"]},
        },
    }
    header = (
        "# Del-annotering pr. view (Fase 0-draft). Gælder for ALLE seeds (silhuetten er pixel-identisk).\n"
        "# Genereret af scripts/draft_parts.py: grove regioner ∩ forgrundsmaske (∩/∖ informationsmaske).\n"
        "# Koordinater: pixels (x, y) i referencebilledet for det pågældende view.\n"
        "# Polygoner fyldes samlet med even-odd-regel: huller (fx mellem løb og gastube) er egne polygoner.\n"
        "# informative = mindst 25 % af delens pixels varierer mellem seeds (info_frac).\n"
        "# NB: handguard_side = metal (gastube/ringe); handguard_wood = træ (ikke-informativ).\n"
    )

    class Dumper(yaml.SafeDumper):
        pass

    def repr_list(d, data):  # punkter og polygoner i flow-stil, så filen er læsbar
        flow = bool(data) and (isinstance(data[0], int) or
                               (isinstance(data[0], list) and bool(data[0]) and isinstance(data[0][0], int)))
        return d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)

    Dumper.add_representer(list, repr_list)
    out = cfg.resolve(cfg.data.parts)
    body = yaml.dump({"views": views, "geometry": geometry}, Dumper=Dumper, sort_keys=False, width=1 << 16)
    out.write_text(header + body, encoding="utf-8")
    print(f"Skrev {out}")


if __name__ == "__main__":
    main()

"""Del-annotering pr. view (`configs/parts.yaml`) og informationsmasker.

Silhuetten er pixel-identisk på tværs af seeds inden for et view (Fase 0), så
én annotering pr. view gælder for alle seeds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class Part:
    name: str
    informative: bool
    polygons: list[np.ndarray]          # hver: (N, 2) int32, (x, y); huller = egne polygoner (even-odd)
    info_frac: float | None = None

    def mask(self, size: tuple[int, int]) -> np.ndarray:
        """Rasterisér delen til en bool-maske. size = (w, h)."""
        m = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(m, [p.reshape(-1, 1, 2) for p in self.polygons], 1)
        return m.astype(bool)

    def bbox(self) -> tuple[int, int, int, int]:
        pts = np.vstack(self.polygons)
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        return int(x0), int(y0), int(x1) + 1, int(y1) + 1


@dataclass
class ViewParts:
    view: str
    size: tuple[int, int]               # (w, h)
    parts: dict[str, Part] = field(default_factory=dict)

    def informative(self) -> list[Part]:
        return [p for p in self.parts.values() if p.informative]


def load_parts(path: Path | str) -> tuple[dict[str, ViewParts], dict]:
    """Returnér ({view: ViewParts}, geometry-sektionen)."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    views = {}
    for v, d in raw["views"].items():
        vp = ViewParts(v, tuple(d["size"]))
        for name, p in d["parts"].items():
            polys = [np.asarray(poly, np.int32).reshape(-1, 2) for poly in p["polygons"]]
            vp.parts[name] = Part(name, bool(p["informative"]), polys, p.get("info_frac"))
        views[v] = vp
    return views, raw.get("geometry", {})


def load_info_mask(path: Path | str) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Informationsmaske mangler: {path} (kør chseed-audit/chseed-preprocess)")
    return m > 127


def mask_to_polygons(mask: np.ndarray, min_area: float = 80, eps: float = 1.5) -> list[np.ndarray]:
    """Konturer (ydre + huller) af en bool-maske som forenklede polygoner.

    Huller er egne polygoner; `cv2.fillPoly` med alle polygoner i ét kald
    fylder efter even-odd-reglen, så hullerne bliver tomme igen.
    """
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        out.append(cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.int32))
    return out

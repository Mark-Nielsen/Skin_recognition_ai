"""Referencebilleder: opdagelse (<root>/{Front,Back,Top}/seed_<N>.webp) og RefBank.

RefBank læser ét skins preprocessede referencer fra `artifacts/refs/<skin>/` som
memory-mappede stakke (`stack_<view>.npy`, N×H×W×4 uint8). Det deles via
OS'ens page cache mellem DataLoader-workers uden kopiering eller dekodning.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

SEED_RE = re.compile(r"^seed_(\d+)\.webp$")


def view_dir(root: Path, view: str) -> Path:
    """Find mappen for et normaliseret view-navn (case-insensitive: 'back' → 'Back/')."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Datamappen findes ikke: {root}")
    for d in root.iterdir():
        if d.is_dir() and d.name.lower() == view:
            return d
    raise FileNotFoundError(f"Mappe til view '{view}' mangler i {root} (forventede fx '{view.capitalize()}/')")


def list_seeds(root: Path, view: str) -> tuple[dict[int, Path], list[str]]:
    """Returnér {seed: sti} udledt af filnavne samt filnavne, der ikke matcher mønsteret."""
    seeds: dict[int, Path] = {}
    unmatched: list[str] = []
    for f in sorted(view_dir(root, view).iterdir()):
        m = SEED_RE.match(f.name)
        if m:
            seeds[int(m.group(1))] = f
        elif f.is_file():
            unmatched.append(f.name)
    return dict(sorted(seeds.items())), unmatched


def refs_dir(artifacts: Path, item_id: str) -> Path:
    return Path(artifacts) / "refs" / item_id


class RefBank:
    """Adgang til preprocessede referencer + masker. Lazy mmap (sikkert at pickle til workers)."""

    def __init__(self, refs_dir: Path | str):
        self.dir = Path(refs_dir)
        meta_p = self.dir / "meta.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"{meta_p} mangler – kør chseed-preprocess først")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.meta = meta
        self.item: str | None = meta.get("item")
        self.views = list(meta["views"])
        self.seeds: list[int] = meta["seeds"]
        self._row = {v: {s: i for i, s in enumerate(meta["views"][v]["seeds"])} for v in self.views}
        self.size = {v: tuple(meta["views"][v]["size"]) for v in self.views}
        self._stacks: dict[str, np.ndarray] = {}
        self._masks: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_stacks"] = {}
        return d

    def stack(self, view: str) -> np.ndarray:
        if view not in self._stacks:
            p = self.dir / f"stack_{view}.npy"
            if not p.exists():
                raise FileNotFoundError(f"{p} mangler – kør chseed-preprocess")
            self._stacks[view] = np.load(p, mmap_mode="r")
        return self._stacks[view]

    def has(self, view: str, seed: int) -> bool:
        return view in self._row and seed in self._row[view]

    def rgba(self, view: str, seed: int) -> np.ndarray:
        """Kopi af referencen (H×W×4 uint8), sikker at modificere."""
        return np.array(self.stack(view)[self._row[view][seed]])

    def masks(self, view: str) -> tuple[np.ndarray, np.ndarray]:
        """(forgrundsmaske, informationsmaske) som bool H×W."""
        if view not in self._masks:
            import cv2
            fg = cv2.imread(str(self.dir / f"fg_mask_{view}.png"), cv2.IMREAD_GRAYSCALE) > 127
            info = cv2.imread(str(self.dir / f"info_mask_{view}.png"), cv2.IMREAD_GRAYSCALE) > 127
            self._masks[view] = (fg, info)
        return self._masks[view]

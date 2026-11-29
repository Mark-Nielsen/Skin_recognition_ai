"""Opdagelse af referencebilleder: <root>/{Front,Back,Top}/seed_<N>.webp."""
from __future__ import annotations

import re
from pathlib import Path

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

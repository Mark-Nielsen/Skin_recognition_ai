"""Deterministiske syntetiske billedsæt på disk (alle skins).

- Syntetisk val (Fase 5): for hvert skin hver `VAL_SEED_STEP`. seed × hver tilstand × n_per,
  "hårde" parametre (flere stickers/HUD/hænder), fast RNG → `artifacts/synthetic_val/multi_<size>/`.
  Bruges aldrig til træning.
- Imprint-sæt: n_per samples pr. klasse med trænings-fordelingen af tilstande. Bruges til at
  initialisere klassevægtene for nye skins (gennemsnitlig embedding pr. klasse).
- Baseline-galleri (Fase 3a): samme som imprint-sættet, men til zero-shot-sammenligning.

Hver sample har sin egen RNG ([base, skin, seed, tilstand, i]), så sættet er identisk uanset
antal processer og rækkefølge.
"""
from __future__ import annotations

import csv
import os
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from chseed.config import Config
from chseed.data.dataset import MODES, SyntheticGenerator, catalog_classes

VAL_RNG = 20261129
GALLERY_RNG = 777
IMPRINT_RNG = 4242
VAL_SEED_STEP = 4
GEN = "v2"  # generator-version: hæv den, når generatoren ændres, så gamle billedsæt ikke genbruges
_GEN: SyntheticGenerator | None = None


def _init(cfg: Config, hard: bool) -> None:
    global _GEN
    cv2.setNumThreads(1)
    _GEN = SyntheticGenerator(cfg, hard=hard)


def _render(job: tuple) -> tuple[str, str, int, str]:
    base, item_idx, item_id, seed, mode_idx, i, path = job
    rng = np.random.default_rng([base, item_idx, seed, mode_idx + 1, i])  # mode_idx = -1: tilfældig tilstand
    mode = MODES[mode_idx] if mode_idx >= 0 else None
    img, meta = _GEN.sample(item_id, seed, rng, mode)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return Path(path).name, item_id, seed, meta["mode"]


def _build(cfg: Config, out: Path, jobs: list, hard: bool, workers: int | None) -> Path:
    """Render de jobs, der mangler i index.csv, og tilføj dem. Et index med flere rækker end jobs
    (fx bygget med et større katalog) er gyldigt, så længe alle jobs er med – hver sample har sin
    egen RNG, så eksisterende billeder er identiske med en ny rendering."""
    index = out / "index.csv"
    rows: list = []
    if index.exists():
        with open(index, newline="", encoding="utf-8") as f:
            rows = [(r["file"], r["item"], int(r["seed"]), r["mode"]) for r in csv.DictReader(f)]
    have = {r[0] for r in rows}
    todo = [j for j in jobs if Path(j[-1]).name not in have]
    if not todo:
        return index
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"[synth] genererer {len(todo)} billeder i {out} med {workers} processer ...", flush=True)
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(cfg, hard)) as pool:
        for k, r in enumerate(pool.imap(_render, todo, chunksize=16), 1):
            rows.append(r)
            if k % 5000 == 0:
                print(f"[synth] {k}/{len(todo)}", flush=True)
    with open(index, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "item", "seed", "mode"])
        w.writerows(rows)
    return index


def _item_index(cfg: Config) -> dict[str, int]:
    return {it.id: k for k, it in enumerate(cfg.items.items)}


def synthetic_val_dir(cfg: Config) -> Path:
    return cfg.artifacts / "synthetic_val" / f"multi_{cfg.model.input_size}_{GEN}"


def build_synthetic_val(cfg: Config, n_per: int = 1, workers: int | None = None) -> Path:
    out = synthetic_val_dir(cfg)
    ii = _item_index(cfg)
    jobs = [(VAL_RNG, ii[it], it, s, mi, i, str(out / f"{MODES[mi]}_{it}_{s}_{i}.jpg"))
            for it, s in catalog_classes(cfg) if s % VAL_SEED_STEP == 0
            for mi in range(len(MODES)) for i in range(n_per)]
    return _build(cfg, out, jobs, hard=True, workers=workers)


def build_imprint_set(cfg: Config, n_per: int = 2, items: list[str] | None = None, workers: int | None = None) -> Path:
    tag = "all" if items is None else "_".join(items)
    out = cfg.artifacts / "imprint" / f"{cfg.model.input_size}_{GEN}_{tag}"
    ii = _item_index(cfg)
    jobs = [(IMPRINT_RNG, ii[it], it, s, -1, i, str(out / f"i_{it}_{s}_{i}.jpg"))
            for it, s in catalog_classes(cfg) if items is None or it in items for i in range(n_per)]
    return _build(cfg, out, jobs, hard=False, workers=workers)


def build_gallery(cfg: Config, n_per: int = 8, workers: int | None = None) -> Path:
    out = cfg.artifacts / "eval" / "baseline_gallery" / f"multi_{cfg.model.input_size}_{GEN}"
    ii = _item_index(cfg)
    jobs = [(GALLERY_RNG, ii[it], it, s, -1, i, str(out / f"g_{it}_{s}_{i}.jpg"))
            for it, s in catalog_classes(cfg) for i in range(n_per)]
    return _build(cfg, out, jobs, hard=False, workers=workers)


def read_index(index: Path) -> list[dict]:
    with open(index, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["path"] = index.parent / r["file"]
        r["seed"] = int(r["seed"])
    return rows


def load_images(paths: list[Path]) -> np.ndarray:
    """→ N×H×W×3 uint8 RGB."""
    return np.stack([cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in paths])

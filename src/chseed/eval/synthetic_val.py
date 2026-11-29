"""Deterministiske syntetiske billedsæt på disk.

- Syntetisk val (Fase 5): 3 samples pr. seed pr. tilstand, "hårde" parametre (flere
  stickers/HUD/hænder), fast RNG → `artifacts/synthetic_val/<input_size>/`. Bruges aldrig
  til træning.
- Baseline-galleri (Fase 3a): 8 samples pr. seed med trænings-fordelingen af tilstande.

Hver sample har sin egen RNG ([base, seed, tilstand, i]), så sættet er identisk uanset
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
from chseed.data.dataset import MODES, SyntheticGenerator

VAL_RNG = 20261129
GALLERY_RNG = 777
_GEN: SyntheticGenerator | None = None


def _init(cfg: Config, hard: bool) -> None:
    global _GEN
    cv2.setNumThreads(1)
    _GEN = SyntheticGenerator(cfg, hard=hard)


def _render(job: tuple[int, int, int, int, str]) -> tuple[str, int, str]:
    base, seed, mode_idx, i, path = job
    rng = np.random.default_rng([base, seed, mode_idx + 1, i])  # mode_idx = -1: tilfældig tilstand
    mode = MODES[mode_idx] if mode_idx >= 0 else None
    img, meta = _GEN.sample(seed, rng, mode)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return Path(path).name, seed, meta["mode"]


def _build(cfg: Config, out: Path, jobs: list, hard: bool, workers: int | None) -> Path:
    index = out / "index.csv"
    if index.exists():
        with open(index, encoding="utf-8") as f:
            if sum(1 for _ in f) - 1 == len(jobs):
                return index
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"[synth] genererer {len(jobs)} billeder i {out} med {workers} processer ...", flush=True)
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(cfg, hard)) as pool:
        rows = list(pool.imap(_render, jobs, chunksize=16))
    with open(index, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "seed", "mode"])
        w.writerows(rows)
    return index


def synthetic_val_dir(cfg: Config) -> Path:
    return cfg.artifacts / "synthetic_val" / str(cfg.model.input_size)


def build_synthetic_val(cfg: Config, n_per: int = 3, workers: int | None = None) -> Path:
    from chseed.data.refs import RefBank
    out = synthetic_val_dir(cfg)
    seeds = RefBank(cfg.artifacts / "refs").seeds
    jobs = [(VAL_RNG, s, mi, i, str(out / f"{MODES[mi]}_{s}_{i}.jpg"))
            for s in seeds for mi in range(len(MODES)) for i in range(n_per)]
    return _build(cfg, out, jobs, hard=True, workers=workers)


def build_gallery(cfg: Config, n_per: int = 8, workers: int | None = None) -> Path:
    from chseed.data.refs import RefBank
    out = cfg.artifacts / "eval" / "baseline_gallery" / str(cfg.model.input_size)
    seeds = RefBank(cfg.artifacts / "refs").seeds
    jobs = [(GALLERY_RNG, s, -1, i, str(out / f"g_{s}_{i}.jpg")) for s in seeds for i in range(n_per)]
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

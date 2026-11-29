"""Retrieval-metrikker: top-1/3/10 og MRR ud fra en score-matrix (N × C)."""
from __future__ import annotations

import numpy as np


def ranks(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """0-baseret rang af den korrekte klasse (antal klasser med strengt højere score)."""
    true = scores[np.arange(len(labels)), labels][:, None]
    return (scores > true).sum(1)


def summarize(r: np.ndarray) -> dict:
    if len(r) == 0:
        return {"n": 0}
    return {"n": int(len(r)), "top1": float((r < 1).mean()), "top3": float((r < 3).mean()),
            "top10": float((r < 10).mean()), "mrr": float((1.0 / (r + 1)).mean())}


def grouped(r: np.ndarray, groups: list[str]) -> dict:
    out = {"all": summarize(r)}
    g = np.array(groups)
    for name in sorted(set(groups)):
        out[name] = summarize(r[g == name])
    return out

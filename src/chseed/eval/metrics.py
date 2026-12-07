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


def summarize_multi(r: np.ndarray, item_ok: np.ndarray, r_item: np.ndarray) -> dict:
    """Som summarize + skin-nøjagtighed og top-3 inden for det rigtige skin."""
    out = summarize(r)
    if len(r):
        out.update(item_acc=float(item_ok.mean()), top3_given_item=float((r_item < 3).mean()))
    return out


def grouped_multi(r: np.ndarray, item_ok: np.ndarray, r_item: np.ndarray, groups: list[str]) -> dict:
    out = {"all": summarize_multi(r, item_ok, r_item)}
    g = np.array(groups)
    for name in sorted(set(groups)):
        m = g == name
        out[name] = summarize_multi(r[m], item_ok[m], r_item[m])
    return out

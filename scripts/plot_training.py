"""Træningskurver for et run → <run>/curves.png.

    python scripts/plot_training.py artifacts/runs/<timestamp>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    run = Path(ap.parse_args().run)
    with open(run / "train_log.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["iteration"] != "iteration"]
    it = [int(r["iteration"]) for r in rows]
    val = [json.loads(line) for line in open(run / "val_log.jsonl", encoding="utf-8")]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(it, [float(r["loss"]) for r in rows], lw=1)
    ax[0].set_title("ArcFace-loss (træning)")
    ax[1].plot(it, [float(r["acc"]) for r in rows], lw=1, label="træningsbatch top-1")
    ax[1].set_title("Top-1 på træningsbatches")
    vi = [v["iteration"] for v in val]
    for g, c in (("first_person", "C0"), ("inspect", "C1"), ("part_crop", "C2")):
        ax[2].plot(vi, [v["synthetic"][g]["top3"] for v in val], "o-", c=c, label=f"syntetisk {g}")
    ax[2].plot(vi, [v["real"]["all"]["top3"] for v in val], "s--", c="k", label="real test (kun log)")
    ax[2].set_title("Top-3 på validering")
    ax[2].set_ylim(0, 1.02)
    ax[2].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("iteration")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run / "curves.png", dpi=110)
    print(f"Skrev {run / 'curves.png'}")


if __name__ == "__main__":
    main()

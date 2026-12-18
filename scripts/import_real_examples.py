"""Læg rigtige screenshots fra Real_examples/ ind i det faste testsæt (data/real_test/).

    python scripts/import_real_examples.py [--src Real_examples]

Filnavn: <seed>_<våben>[_back|_inspect].<endelse>, fx 661_ak47.jpg, 601_m9bayonet_back.jpg.
Uden endelse er det den normale spilvisning. Kan køres igen, når der er kommet flere billeder.
Billederne bruges KUN til test, aldrig til træning eller valg af checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path

from chseed.config import load_config

ALIASES = {"stilletto": "stiletto-knife"}


def item_for(name: str, ids: list[str]) -> str:
    """"m9bayonet" → "m9-bayonet", "Bowie" → "bowie-knife"."""
    n = name.lower()
    if n in ALIASES:
        return ALIASES[n]
    short = lambda s: s.replace("-", "").removesuffix("knife")  # noqa: E731
    hits = [i for i in ids if short(i) == n.removesuffix("knife")]
    if len(hits) != 1:
        raise ValueError(f"ukendt våbennavn '{name}'")
    return hits[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Importér rigtige test-screenshots")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--src", default="Real_examples")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ids = [i.id for i in cfg.items.items]
    rt = cfg.resolve(cfg.data.real_test_dir)
    (rt / "images").mkdir(parents=True, exist_ok=True)
    lab = rt / "labels.csv"
    fields = ["filename", "item", "seed", "mode", "has_sticker", "notes"]
    rows = {}
    if lab.exists():
        with open(lab, newline="", encoding="utf-8") as f:
            rows = {r["filename"]: r for r in csv.DictReader(f)}
    n = 0
    for p in sorted(cfg.resolve(args.src).iterdir()):
        m = re.fullmatch(r"(\d+)_([A-Za-z0-9]+)(?:_(back|inspect))?", p.stem)
        if not m:
            print(f"springer over: {p.name}")
            continue
        shutil.copy2(p, rt / "images" / p.name)
        old = rows.get(p.name, {})
        rows[p.name] = {"filename": p.name, "item": item_for(m[2], ids), "seed": int(m[1]),
                        "mode": "inspect" if m[3] else "first_person",
                        "has_sticker": old.get("has_sticker", 0), "notes": m[3] or ""}
        n += 1
    with open(lab, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows.values())
    print(f"{n} billeder importeret, {len(rows)} i alt i {lab}")


if __name__ == "__main__":
    main()

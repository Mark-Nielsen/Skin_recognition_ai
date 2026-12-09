"""Træn og kalibrér specialister én ad gangen (kan afbrydes og genstartes).

    python scripts/train_specialists.py                       # alle skins uden færdig specialist
    python scripts/train_specialists.py --items nomad-knife karambit
    python scripts/train_specialists.py --eval                # kør chseed-eval --pipeline til sidst

Et skin er færdigt, når artifacts/specialists/<skin>/index.json passer til best.pt. Ellers trænes
det (chseed-train --profile low --item <skin>) og kalibreres (chseed-build-index --item <skin>).
Blev en træning afbrudt, genoptages den fra den nyeste last.pt i artifacts/runs/*_<skin>/; er den
kørt færdig, og mangler kun index.json, kalibreres der bare.
Hvert skin kører i sin egen proces, så hukommelsen frigives imellem. Log: artifacts/logs/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch

from chseed.config import load_config
from chseed.retrieval.index import index_valid

BIN = Path(sys.executable).parent


def tool(name: str) -> str:
    exe = BIN / (name + (".exe" if sys.platform == "win32" else ""))
    return str(exe if exe.exists() else name)


def last_run(cfg, item: str, total: int) -> tuple[Path | None, bool]:
    """(last.pt at genoptage fra, om træningen allerede er kørt færdig) for skinnets nyeste run."""
    runs = sorted((cfg.artifacts / "runs").glob(f"*_{item}"), reverse=True)
    for r in runs:
        last = r / "last.pt"
        if last.exists():
            try:
                it = torch.load(last, map_location="cpu", weights_only=False).get("iteration", 0)
            except Exception:  # halvt skrevet checkpoint fra et nedbrud → prøv et ældre run
                continue
            return (last, False) if it < total else (None, True)
    return None, False


def run(cmd: list[str], log: Path) -> int:
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser(description="Træn alle manglende specialister")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--items", nargs="*", default=None, help="skins i den rækkefølge, de skal trænes")
    ap.add_argument("--eval", action="store_true", help="kør chseed-eval --pipeline bagefter")
    ap.add_argument("--pause", type=int, default=90,
                    help="sekunder mellem jobs, så RAM og GPU er frigivet, før næste starter")
    ap.add_argument("--iterations", type=int, default=None,
                    help="overstyr profilens iterationer (fx flere for skins, som init-modellen ikke kender)")
    args = ap.parse_args()
    cfg = load_config(args.config, "low")
    items = args.items or [it.id for it in cfg.items.items]
    logs = cfg.artifacts / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    todo = [it for it in items if not index_valid(cfg, it)]
    print(f"[kø] {len(items) - len(todo)} færdige, {len(todo)} mangler: {', '.join(todo)}", flush=True)
    for n, item in enumerate(todo, 1):
        if n > 1 and args.pause > 0:
            time.sleep(args.pause)
        log = logs / f"specialist_{item}.log"
        t0 = time.time()
        total = args.iterations or cfg.train.iterations
        cmd = [tool("chseed-train"), "--config", args.config, "--profile", "low", "--item", item]
        if args.iterations:
            cmd += ["--iterations", str(args.iterations)]
        resume, trained = last_run(cfg, item, total)
        trained = trained and (cfg.specialist_dir(item) / "best.pt").exists()
        if resume:
            cmd += ["--resume", str(resume)]
        if trained:  # fx index.json ødelagt af et nedbrud: kun kalibrering mangler
            print(f"[kø] {n}/{len(todo)} {item}: allerede trænet, kalibrerer → {log}", flush=True)
        else:
            print(f"[kø] {n}/{len(todo)} {item}: træner{' (genoptager)' if resume else ''} → {log}", flush=True)
            if run(cmd, log) != 0:
                print(f"[kø] {item}: træningen fejlede – se {log}", flush=True)
                continue
        if run([tool("chseed-build-index"), "--config", args.config, "--item", item], log) != 0:
            print(f"[kø] {item}: kalibreringen fejlede – se {log}", flush=True)
            continue
        print(f"[kø] {item}: færdig på {(time.time() - t0) / 60:.0f} min", flush=True)
    if args.eval:
        if todo and args.pause > 0:
            time.sleep(args.pause)
        run([tool("chseed-eval"), "--config", args.config, "--pipeline"], logs / "pipeline_eval.log")
        print(f"[kø] pipeline-evaluering: {cfg.artifacts / 'eval' / 'pipeline.md'}", flush=True)


if __name__ == "__main__":
    main()

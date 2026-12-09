"""Fase 6 – kalibrering af specialister.

    chseed-build-index --item karambit      # én specialist
    chseed-build-index --all                # alle trænede specialister uden (gyldigt) index

Skriver `artifacts/specialists/<skin>/index.json` (ckpt-hash, T, logit_p5, k, input_size, val-tal).
Alt kalibreres på skinnets del af det syntetiske val-sæt; real-test-billeder bruges aldrig.
  - T: temperature scaling af seed-sandsynligheden over de K kandidater (min. NLL).
  - logit_p5: 5.-percentil af top-1-logit for korrekte val-forudsigelser (lav-sikkerheds-tærskel).
Routerens temperatur kalibreres under chseed-train-router.
Re-ranking (slået fra efter ablationen i Fase 5) indgår ikke i specialist-pipelinen.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from chseed.config import Config, load_config
from chseed.io import atomic_write_text
from chseed.retrieval.predict import ckpt_hash, combine

T_GRID = np.exp(np.linspace(np.log(0.05), np.log(10), 120))


def fit_temperature(final_k: np.ndarray, pos: np.ndarray) -> float:
    """final_k: N×K, pos: index af korrekt kandidat (−1 = ikke i top-K, udelades)."""
    m = pos >= 0
    f, p = final_k[m], pos[m]
    best, best_nll = 1.0, np.inf
    for T in T_GRID:
        z = f / T
        z = z - z.max(1, keepdims=True)
        nll = -(z[np.arange(len(p)), p] - np.log(np.exp(z).sum(1))).mean()
        if nll < best_nll:
            best, best_nll = float(T), float(nll)
    return best


def top3(final_k: np.ndarray, pos: np.ndarray) -> float:
    order = np.argsort(-final_k, 1)[:, :3]
    return float(((order == pos[:, None]) & (pos[:, None] >= 0)).any(1).mean())


@torch.no_grad()
def val_logits(ev, model, head, k: int, tta: bool) -> dict:
    """Pr. val-query: top-K logits og den korrekte klasses position (−1 = ikke i top-K)."""
    paths, y, modes, _ = ev.synthetic()
    fn = lambda x: head.cosine(model(x)) * head.s  # noqa: E731
    lk, pos, n = [], [], 0
    for x in ev._batches(paths):
        s = ev._batch_scores(fn, x, tta)
        yt = torch.from_numpy(y[n:n + len(x)]).to(ev.device)
        n += len(x)
        v, c = s.topk(k, dim=1)
        lk.append(v.cpu())
        pos.append(torch.where(c == yt[:, None], torch.arange(k, device=ev.device), -1).amax(1).cpu())
    return {"lk": torch.cat(lk).numpy(), "pos": torch.cat(pos).numpy(), "modes": np.array(modes)}


def build_index(cfg: Config, item: str, device: torch.device) -> dict:
    from chseed.eval.evaluate import Evaluator
    from chseed.model.train import load_model

    ckpt = cfg.specialist_dir(item) / "best.pt"
    model, head, mcfg, classes = load_model(ckpt, device)
    k = min(cfg.retrieval.k, len(classes))
    tta = cfg.retrieval.tta_flip
    ev = Evaluator(mcfg, device, use_detector=False, classes=classes)
    d = val_logits(ev, model, head, k, tta)
    lk, pos = d["lk"], d["pos"]
    correct = pos == 0
    final = combine(lk, None, 0.0)
    meta = {"item": item, "ckpt": str(ckpt), "ckpt_hash": ckpt_hash(ckpt), "input_size": mcfg.model.input_size,
            "k": k, "tta_flip": tta, "temperature": fit_temperature(final, pos),
            "logit_p5": float(np.percentile(lk[correct, 0], 5)) if correct.any() else float("-inf"),
            "n_classes": len(classes), "n_val": int(len(pos)),
            "val_top1": float(correct.mean()), "val_top3": top3(final, pos),
            "val_top3_by_mode": {str(m): top3(final[d["modes"] == m], pos[d["modes"] == m])
                                 for m in dict.fromkeys(d["modes"])}}
    atomic_write_text(cfg.specialist_dir(item) / "index.json", json.dumps(meta, indent=1))
    return meta


def index_valid(cfg: Config, item: str) -> bool:
    d = cfg.specialist_dir(item)
    if not (d / "best.pt").exists() or not (d / "index.json").exists():
        return False
    try:
        meta = json.loads((d / "index.json").read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):  # halvt skrevet fil fra et nedbrud → byg igen
        return False
    return meta.get("ckpt_hash") == ckpt_hash(d / "best.pt")


def main() -> None:
    ap = argparse.ArgumentParser(description="Kalibrér specialister (T, logit_p5)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--profile", default="low", help="bestemmer val-sættets opløsning (low = 336)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--item", help="skin-id")
    g.add_argument("--all", action="store_true", help="alle trænede specialister uden gyldigt index")
    ap.add_argument("--force", action="store_true", help="byg igen, selv om index'et er gyldigt")
    args = ap.parse_args()

    from chseed.model.embedder import pick_device
    cfg = load_config(args.config, args.profile)
    device = pick_device()
    items = [args.item] if args.item else [it.id for it in cfg.items.items
                                           if (cfg.specialist_dir(it.id) / "best.pt").exists()]
    for item in items:
        if args.all and not args.force and index_valid(cfg, item):
            print(f"[index] {item}: index er allerede gyldigt")
            continue
        m = build_index(cfg, item, device)
        print(f"[index] {item}: T={m['temperature']:.3f} logit_p5={m['logit_p5']:.2f} "
              f"val top1 {m['val_top1']:.3f} top3 {m['val_top3']:.3f} {m['val_top3_by_mode']}", flush=True)


if __name__ == "__main__":
    main()

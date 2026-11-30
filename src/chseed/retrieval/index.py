"""Fase 6 – index og kalibrering.

    chseed-build-index --config configs/default.yaml --ckpt artifacts/ckpt/best.pt

Skriver `artifacts/index/meta.json` (ckpt-hash, β, T, tærskler, input_size, seed-liste) og –
hvis re-ranking hjælper – `local_features/` (precomputed referencefeatures).
Alt kalibreres på det syntetiske val-sæt; real-test-billeder bruges aldrig.
  - β (re-rank-vægt): grid 0..2 på et delsæt af val (re-ranking er dyr), maks. top-3.
  - T: temperature scaling (min. NLL over de K kandidater).
  - logit_p5: 5.-percentil af top-1-logit for korrekte val-forudsigelser.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from chseed.config import load_config
from chseed.data.dataset import MODES
from chseed.eval.synthetic_val import VAL_RNG
from chseed.retrieval.predict import ckpt_hash, combine

BETA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Byg index + kalibrér (β, T, tærskler)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--rerank-subset", type=int, default=40, help="val-queries pr. tilstand til β-kalibrering")
    args = ap.parse_args()

    from chseed.data.dataset import SyntheticGenerator
    from chseed.eval.evaluate import Evaluator
    from chseed.model.embedder import pick_device
    from chseed.model.train import load_model

    cfg = load_config(args.config)
    ckpt = args.ckpt or cfg.artifacts / "ckpt" / "best.pt"
    device = pick_device()
    model, head, mcfg, seeds = load_model(ckpt, device)
    k = min(cfg.retrieval.k, len(seeds))
    tta = cfg.retrieval.tta_flip
    out = cfg.artifacts / "index"
    out.mkdir(parents=True, exist_ok=True)

    # 1) Logits på hele det syntetiske val-sæt
    ev = Evaluator(mcfg, device, use_detector=False)
    imgs, y, modes = ev.synthetic()
    logits = ev._scores(lambda x: head.cosine(model(x)) * head.s, imgs, tta)
    cand = np.argsort(-logits, 1)[:, :k]
    lk = np.take_along_axis(logits, cand, 1)
    pos = np.array([int(np.nonzero(c == t)[0][0]) if t in c else -1 for c, t in zip(cand, y)])
    correct = cand[:, 0] == y
    logit_p5 = float(np.percentile(lk[correct, 0], 5)) if correct.any() else float("-inf")

    # 2) Re-ranking: β på et delsæt (queries gen-renderes i høj opløsning med samme RNG)
    beta, rr_report = 0.0, None
    if cfg.retrieval.rerank.enabled:
        from chseed.retrieval.rerank import Reranker
        rr = Reranker(cfg, out, device)
        gen = SyntheticGenerator(mcfg, hard=True)
        gen.raw = True
        from chseed.eval.synthetic_val import build_synthetic_val, read_index
        files = [r["file"] for r in read_index(build_synthetic_val(mcfg))]  # <mode>_<seed>_<i>.jpg
        rng = np.random.default_rng(0)
        sub = []
        for mi, mname in enumerate(MODES):
            idx = [i for i, m in enumerate(modes) if m == mname]
            sub += list(rng.choice(idx, min(args.rerank_subset, len(idx)), replace=False))
        sub = np.array(sorted(sub))
        inl = np.zeros((len(sub), k))
        t0 = time.perf_counter()
        for j, i in enumerate(sub):
            seed = seeds[y[i]]
            mi = MODES.index(modes[i])
            rep = int(files[i].rsplit("_", 1)[1].split(".")[0])
            q, _ = gen.sample(seed, np.random.default_rng([VAL_RNG, seed, mi + 1, rep]), MODES[mi])
            inl[j], _ = rr.inliers(q, [seeds[c] for c in cand[i]])
            if (j + 1) % 20 == 0:
                print(f"[index] re-rank {j + 1}/{len(sub)} ({(time.perf_counter() - t0) / (j + 1):.1f} s/query)", flush=True)
        per_beta = {}
        for b in BETA_GRID:
            f = combine(lk[sub], inl, b)
            per_beta[b] = {"top3": top3(f, pos[sub]),
                           **{m: top3(f[np.array(modes)[sub] == m], pos[sub][np.array(modes)[sub] == m]) for m in MODES}}
        beta = max(BETA_GRID, key=lambda b: (round(per_beta[b]["top3"], 4), -b))
        rr_report = {"n_queries": int(len(sub)), "per_beta": per_beta, "chosen_beta": beta,
                     "sec_per_query": (time.perf_counter() - t0) / len(sub),
                     "mean_inliers_true": float(np.mean([inl[j, pos[i]] for j, i in enumerate(sub) if pos[i] >= 0])),
                     "mean_inliers_other": float(np.mean([np.delete(inl[j], pos[i]).mean() for j, i in enumerate(sub)
                                                          if pos[i] >= 0]))}
        print(f"[index] β-grid (top-3 på delsæt): " + ", ".join(f"{b}: {v['top3']:.3f}" for b, v in per_beta.items()))
        print(f"[index] valgt β = {beta}")

    # 3) Temperatur
    if beta > 0:
        T = fit_temperature(combine(lk[sub], inl, beta), pos[sub])
    else:
        T = fit_temperature(combine(lk, None, 0.0), pos)

    lf = None
    if beta > 0 and cfg.retrieval.rerank.cache == "precomputed":
        lf = rr.precompute(out)
        print(f"[index] local_features: {lf['gb']} GB")
    meta = {"ckpt": str(ckpt), "ckpt_hash": ckpt_hash(ckpt), "input_size": mcfg.model.input_size, "k": k,
            "tta_flip": tta, "beta": beta, "temperature": T, "logit_p5": logit_p5,
            "conf_threshold": cfg.web.conf_threshold, "seeds": seeds,
            "rerank": {"matcher": cfg.retrieval.rerank.matcher, "enabled_in_config": cfg.retrieval.rerank.enabled,
                       "calibration": rr_report, "local_features": lf},
            "val_top3_no_rerank": top3(lk, pos)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[index] skrev {out / 'meta.json'}: β={beta} T={T:.3f} logit_p5={logit_p5:.2f}")


if __name__ == "__main__":
    main()

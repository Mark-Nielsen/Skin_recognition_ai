"""Fase 6 – index og kalibrering (alle skins).

    chseed-build-index --ckpt artifacts/ckpt/best.pt

Skriver `artifacts/index/meta.json` (ckpt-hash, β, T, T_item, tærskler, input_size, skins) og –
hvis re-ranking hjælper – `local_features/` (precomputed referencefeatures pr. skin).
Alt kalibreres på det syntetiske val-sæt; real-test-billeder bruges aldrig.
  - T_item: temperature scaling af skin-sandsynligheden (min. NLL; score pr. skin = max logit).
  - β (re-rank-vægt): grid 0..2 på et delsæt af val (re-ranking er dyr), maks. top-3.
  - T: temperature scaling af seed-sandsynligheden over de K kandidater i det rigtige skin.
  - logit_p5: 5.-percentil af top-1-logit for korrekte val-forudsigelser.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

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


@torch.no_grad()
def val_logits(ev, model, head, k: int, tta: bool) -> dict:
    """Pr. val-query: skin-scores, top-K logits inden for det rigtige skin og den rigtiges position."""
    paths, y, modes, items = ev.synthetic()
    n_items = len(ev.item_ids)
    fn = lambda x: head.cosine(model(x)) * head.s  # noqa: E731
    iscores, lk, cands, pos, n = [], [], [], [], 0
    for x in ev._batches(paths):
        s = ev._batch_scores(fn, x, tta)
        yt = torch.from_numpy(y[n:n + len(x)]).to(ev.device)
        n += len(x)
        isc = torch.full((len(x), n_items), -torch.inf, device=ev.device)
        iscores.append(isc.scatter_reduce(1, ev.item_of.expand(len(x), -1), s, "amax").cpu())
        same = ev.item_of[None, :] == ev.item_of[yt][:, None]
        v, c = s.masked_fill(~same, -torch.inf).topk(k, dim=1)
        lk.append(v.cpu())
        cands.append(c.cpu())
        pos.append(torch.where(c == yt[:, None], torch.arange(k, device=ev.device), -1).amax(1).cpu())
    return {"item_scores": torch.cat(iscores).numpy(), "lk": torch.cat(lk).numpy(), "cand": torch.cat(cands).numpy(),
            "pos": torch.cat(pos).numpy(), "y": y, "modes": modes, "items": items}


def main() -> None:
    ap = argparse.ArgumentParser(description="Byg index + kalibrér (T_item, β, T, tærskler)")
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
    model, head, mcfg, classes = load_model(ckpt, device)
    k = cfg.retrieval.k
    tta = cfg.retrieval.tta_flip
    out = cfg.artifacts / "index"
    out.mkdir(parents=True, exist_ok=True)

    # 1) Logits på hele det syntetiske val-sæt
    ev = Evaluator(mcfg, device, use_detector=False, classes=classes)
    d = val_logits(ev, model, head, k, tta)
    lk, pos, modes = d["lk"], d["pos"], d["modes"]
    true_item = ev.item_of.cpu().numpy()[d["y"]]
    item_ok = d["item_scores"].argmax(1) == true_item
    correct = (pos == 0) & item_ok
    logit_p5 = float(np.percentile(lk[correct, 0], 5)) if correct.any() else float("-inf")
    # Skin-temperatur (NLL over skins)
    T_item = fit_temperature(d["item_scores"], true_item)
    print(f"[index] skin-nøjagtighed {item_ok.mean():.4f}, T_item={T_item:.3f}")

    # 2) Re-ranking: β på et delsæt (queries gen-renderes i høj opløsning med samme RNG)
    beta, rr_report = 0.0, None
    if cfg.retrieval.rerank.enabled:
        from chseed.retrieval.rerank import Reranker
        rr = Reranker(cfg, out, device)
        gen = SyntheticGenerator(mcfg, hard=True)
        gen.raw = True
        paths = ev.synthetic()[0]
        ii = {it: j for j, it in enumerate(ev.item_ids)}
        rng = np.random.default_rng(0)
        sub = []
        for mname in MODES:
            idx = [i for i, m in enumerate(modes) if m == mname]
            sub += list(rng.choice(idx, min(args.rerank_subset, len(idx)), replace=False))
        sub = np.array(sorted(sub))
        inl = np.zeros((len(sub), k))
        t0 = time.perf_counter()
        for j, i in enumerate(sub):
            item, seed = classes[d["y"][i]]
            mi = MODES.index(modes[i])
            rep = int(paths[i].stem.rsplit("_", 1)[1])  # <mode>_<skin>_<seed>_<i>.jpg
            q, _ = gen.sample(item, seed, np.random.default_rng([VAL_RNG, ii[item], seed, mi + 1, rep]), MODES[mi])
            inl[j], _ = rr.inliers(q, item, [classes[c][1] for c in d["cand"][i]])
            if (j + 1) % 20 == 0:
                print(f"[index] re-rank {j + 1}/{len(sub)} ({(time.perf_counter() - t0) / (j + 1):.1f} s/query)", flush=True)
        ms = np.array(modes)[sub]
        per_beta = {b: {"top3": top3(combine(lk[sub], inl, b), pos[sub]),
                        **{m: top3(combine(lk[sub], inl, b)[ms == m], pos[sub][ms == m]) for m in MODES}}
                    for b in BETA_GRID}
        beta = max(BETA_GRID, key=lambda b: (round(per_beta[b]["top3"], 4), -b))
        rr_report = {"n_queries": int(len(sub)), "per_beta": per_beta, "chosen_beta": beta,
                     "sec_per_query": (time.perf_counter() - t0) / len(sub)}
        print("[index] β-grid (top-3 på delsæt): " + ", ".join(f"{b}: {v['top3']:.3f}" for b, v in per_beta.items()))
        print(f"[index] valgt β = {beta}")

    # 3) Seed-temperatur
    T = fit_temperature(combine(lk[sub], inl, beta), pos[sub]) if beta > 0 else fit_temperature(combine(lk, None, 0.0), pos)

    lf = None
    if beta > 0 and cfg.retrieval.rerank.cache == "precomputed":
        lf = rr.precompute(ev.item_ids)
        print(f"[index] local_features: {lf['gb']} GB")
    per_item = {it: round(float(item_ok[np.array(d["items"]) == it].mean()), 4) for it in ev.item_ids}
    meta = {"ckpt": str(ckpt), "ckpt_hash": ckpt_hash(ckpt), "input_size": mcfg.model.input_size, "k": k,
            "tta_flip": tta, "beta": beta, "temperature": T, "item_temperature": T_item, "logit_p5": logit_p5,
            "conf_threshold": cfg.web.conf_threshold, "items": ev.item_ids, "n_classes": len(classes),
            "rerank": {"matcher": cfg.retrieval.rerank.matcher, "enabled_in_config": cfg.retrieval.rerank.enabled,
                       "calibration": rr_report, "local_features": lf},
            "val_item_acc": float(item_ok.mean()), "val_item_acc_per_item": per_item,
            "val_top3_given_item": top3(lk, pos)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[index] skrev {out / 'meta.json'}: β={beta} T={T:.3f} T_item={T_item:.3f} logit_p5={logit_p5:.2f}")


if __name__ == "__main__":
    main()

"""Evaluering af hele programmet: router → specialist.

    chseed-eval --pipeline

Syntetisk val (det faste sæt, alle skins):
  router       andel, hvor routeren vælger det rigtige skin
  top3|skin    specialistens top-3 på sit eget skins billeder (= svaret, når skinnet vælges manuelt)
  top3         ende-til-ende: routeren vælger rigtigt OG seedet er i specialistens top-3
Kun skins med en trænet specialist tæller med i top3|skin og top3.
Real test: hver billede køres gennem den rigtige Predictor (detektor, crops, router, specialist),
både automatisk og med skinnet valgt.
Skriver artifacts/eval/pipeline.json og pipeline.md.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from chseed.config import Config
from chseed.data.dataset import MODES


def _rate(x: np.ndarray) -> float | None:
    return round(float(x.mean()), 4) if len(x) else None


def run_pipeline_eval(cfg: Config, use_detector: bool = True) -> Path:
    from chseed.eval.evaluate import Evaluator
    from chseed.io import load_rgb
    from chseed.model.embedder import pick_device
    from chseed.model.router import RouterEval, load_router
    from chseed.model.train import load_model
    from chseed.retrieval.predict import Predictor

    device = pick_device()
    items = [it.id for it in cfg.items.items]
    router, rmeta = load_router(cfg.router_dir / "router.pt", device)
    rev = RouterEval(cfg, device, use_detector=False)
    rres = rev.run(router)
    pred = np.array([rmeta["items"][j] for j in rres["_logits"].argmax(1)])
    true = rev.item_of_row
    modes = rev.modes
    router_ok = pred == true
    del router
    torch.cuda.empty_cache()

    row_of = {str(p): i for i, p in enumerate(rev.paths)}
    rank = np.full(len(rev.paths), -1)  # −1 = ingen specialist
    available = [it for it in items if (cfg.specialist_dir(it) / "index.json").exists()]
    for it in available:
        model, head, mcfg, classes = load_model(cfg.specialist_dir(it) / "best.pt", device)
        ev = Evaluator(mcfg, device, use_detector=False, classes=classes)
        paths, y, _, _ = ev.synthetic()
        o = ev.score_stream(lambda x: head.cosine(model(x)), ev._batches(paths), y, cfg.retrieval.tta_flip)
        rank[[row_of[str(p)] for p in paths]] = o["rank"]
        print(f"[pipeline] {it}: top3|skin {(o['rank'] < 3).mean():.3f}", flush=True)
        del model, head
        torch.cuda.empty_cache()

    has = rank >= 0
    spec_ok = (rank >= 0) & (rank < 3)

    def group(mask: np.ndarray) -> dict:
        m2 = mask & has
        return {"n": int(mask.sum()), "router": _rate(router_ok[mask]), "n_with_specialist": int(m2.sum()),
                "top3_given_item": _rate(spec_ok[m2]), "top1_given_item": _rate((rank == 0)[m2]),
                "top3": _rate((router_ok & spec_ok)[m2])}

    res = {"specialists": available,
           "synthetic": {"all": group(np.ones(len(true), bool)), **{m: group(modes == m) for m in MODES}},
           "synthetic_by_item": {it: group(true == it) for it in items},
           "router_confusion": {it: dict(zip(*np.unique(pred[true == it], return_counts=True)))
                                for it in items}}
    res["router_confusion"] = {k: {a: int(b) for a, b in v.items() if a != k} for k, v in res["router_confusion"].items()}

    # Real test gennem den rigtige pipeline
    rt = cfg.resolve(cfg.data.real_test_dir)
    real = []
    if (rt / "labels.csv").exists():
        predictor = Predictor(cfg, device=device, use_detector=use_detector)
        with open(rt / "labels.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            item, seed = r.get("item") or "ak-47", int(r["seed"])
            rgb = load_rgb(rt / "images" / r["filename"])
            auto = predictor.predict(rgb)
            d = {"filename": r["filename"], "item": item, "seed": seed, "mode": r.get("mode"),
                 "router_item": auto["item"]["id"], "router_p": auto["item"]["probability"],
                 "auto_top3": [x["seed"] for x in auto["results"]],
                 "auto_hit": auto["item"]["id"] == item and seed in [x["seed"] for x in auto["results"]]}
            if predictor._by_id[item]["available"]:
                forced = predictor.predict(rgb, item=item)
                d["forced_top3"] = [x["seed"] for x in forced["results"]]
                d["forced_hit"] = seed in d["forced_top3"]
            real.append(d)
    res["real_detail"] = real
    res["real"] = {"n": len(real), "router": sum(d["router_item"] == d["item"] for d in real),
                   "auto_top3": sum(d["auto_hit"] for d in real),
                   "forced_top3": sum(d.get("forced_hit", False) for d in real)}

    out = cfg.artifacts / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pipeline.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = out / "pipeline.md"
    md.write_text(render_md(res), encoding="utf-8")
    print(md.read_text(encoding="utf-8"))
    return md


def render_md(res: dict) -> str:
    f = lambda v: "–" if v is None else f"{v:.3f}"  # noqa: E731
    L = ["# Router → specialist", "",
         f"Specialister: {len(res['specialists'])} ({', '.join(res['specialists'])})", "",
         "| Syntetisk val | n | Router (skin) | Top-3 \\| skin | Top-3 ende-til-ende |", "|---|---|---|---|---|"]
    for g, m in res["synthetic"].items():
        L.append(f"| {g} | {m['n']} | {f(m['router'])} | {f(m['top3_given_item'])} | {f(m['top3'])} |")
    L += ["", "| Skin | Router | Top-3 \\| skin | Top-3 ende-til-ende | Forvekslet med |", "|---|---|---|---|---|"]
    for it, m in res["synthetic_by_item"].items():
        conf = sorted(res["router_confusion"].get(it, {}).items(), key=lambda kv: -kv[1])[:2]
        L.append(f"| {it} | {f(m['router'])} | {f(m['top3_given_item'])} | {f(m['top3'])} | "
                 + ", ".join(f"{a} ({b})" for a, b in conf) + " |")
    r = res["real"]
    L += ["", f"## Real test ({r['n']} billeder)", "",
          f"Router rigtig: {r['router']}/{r['n']} · top-3 automatisk: {r['auto_top3']}/{r['n']} · "
          f"top-3 med skinnet valgt: {r['forced_top3']}/{r['n']}", "",
          "| Fil | Skin | Seed | Router | p | Top-3 auto | Top-3 valgt |", "|---|---|---|---|---|---|---|"]
    for d in res["real_detail"]:
        L.append(f"| {d['filename']} | {d['item']} | {d['seed']} | {d['router_item']} | {d['router_p']:.2f} | "
                 f"{d['auto_top3']} | {d.get('forced_top3', '–')} |")
    return "\n".join(L) + "\n"

"""Evaluering på syntetisk val og real test.

    chseed-eval --config ... --ckpt artifacts/ckpt/best.pt --set synthetic|real|both [--no-tta] [--no-detector]
    chseed-eval --config ... --baseline [--profile low]          # Fase 3a: zero-shot DINOv2

Fine-tuned: score pr. seed = ArcFace-cosinus (max over sub-centre), med flip-TTA max.
Baseline:   frossen DINOv2 (CLS ⊕ mean-patch), galleri af 8 syntetiske queries pr. seed,
            score pr. seed = max cos-sim over seedets galleri-poster.
Real-test-billederne bruges kun til rapportering.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from chseed.config import Config, load_config
from chseed.data.refs import RefBank
from chseed.eval.metrics import grouped, ranks
from chseed.eval.synthetic_val import build_gallery, build_synthetic_val, load_images, read_index
from chseed.io import letterbox, load_rgb


class Evaluator:
    def __init__(self, cfg: Config, device: torch.device, use_detector: bool | None = None):
        self.cfg, self.device = cfg, device
        self.use_detector = cfg.detector.enabled if use_detector is None else use_detector
        self.seeds = RefBank(cfg.artifacts / "refs").seeds
        self.idx = {s: i for i, s in enumerate(self.seeds)}
        self._syn = None
        self._real = None

    # ------------------------------------------------------------------ data
    def synthetic(self):
        if self._syn is None:
            rows = read_index(build_synthetic_val(self.cfg))
            imgs = load_images([r["path"] for r in rows])
            self._syn = (imgs, np.array([self.idx[r["seed"]] for r in rows]), [r["mode"] for r in rows])
        return self._syn

    def real(self):
        if self._real is None:
            rt = self.cfg.resolve(self.cfg.data.real_test_dir)
            with open(rt / "labels.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            det = None
            if self.use_detector:
                from chseed.retrieval.detect import RifleDetector
                det = RifleDetector(self.cfg.detector, str(self.device))
            from chseed.retrieval.detect import query_crop
            imgs, labels, meta = [], [], []
            for r in rows:
                crop, info = query_crop(load_rgb(rt / "images" / r["filename"]), det)
                imgs.append(letterbox(crop, self.cfg.model.input_size))
                labels.append(self.idx[int(r["seed"])])
                meta.append({**r, **info})
            del det
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._real = (np.stack(imgs), np.array(labels), meta)
        return self._real

    # --------------------------------------------------------------- scoring
    @torch.no_grad()
    def _batched(self, fn, imgs: np.ndarray, flip: bool, bs: int = 128) -> torch.Tensor:
        out = []
        amp = self.device.type == "cuda"
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(imgs[i:i + bs]).permute(0, 3, 1, 2).to(self.device)
            if flip:
                x = x.flip(-1)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                out.append(fn(x).float().cpu())
        return torch.cat(out)

    def _scores(self, fn, imgs: np.ndarray, tta: bool) -> np.ndarray:
        s = self._batched(fn, imgs, flip=False)
        if tta:
            s = torch.maximum(s, self._batched(fn, imgs, flip=True))
        return s.numpy()

    def _report(self, sets, score_fn, tta: bool) -> dict:
        res = {}
        if "synthetic" in sets:
            imgs, y, modes = self.synthetic()
            r = ranks(self._scores(score_fn, imgs, tta), y)
            res["synthetic"] = grouped(r, modes)
        if "real" in sets:
            imgs, y, meta = self.real()
            sc = self._scores(score_fn, imgs, tta)
            r = ranks(sc, y)
            res["real"] = grouped(r, [m["mode"] for m in meta])
            res["real"].update({f"sticker_{k}": v for k, v in
                                grouped(r, [m["has_sticker"] for m in meta]).items() if k != "all"})
            res["real_detail"] = [{"filename": m["filename"], "seed": int(m["seed"]), "rank": int(rk) + 1,
                                   "top3": [self.seeds[j] for j in np.argsort(-s)[:3]], "crop": m["box"],
                                   "crop_source": m["source"]} for m, rk, s in zip(meta, r, sc)]
        return res

    def evaluate_finetuned(self, model, head, sets=("synthetic", "real"), tta: bool = True) -> dict:
        return self._report(sets, lambda x: head.cosine(model(x)), tta)

    def evaluate_baseline(self, sets=("synthetic", "real"), tta: bool = True) -> dict:
        from chseed.model.embedder import Embedder
        cfg = self.cfg
        model = Embedder(cfg.model.backbone, cfg.model.embed_dim, cfg.model.input_size, pretrained=True).to(self.device).eval()
        feat = lambda x: F.normalize(model.features(x).float(), dim=1)  # noqa: E731
        rows = read_index(build_gallery(cfg))
        rows.sort(key=lambda r: (self.idx[r["seed"]], r["file"]))
        n_per = len(rows) // len(self.seeds)
        g = self._batched(feat, load_images([r["path"] for r in rows]), flip=False).to(self.device)

        def score(x):
            s = feat(x) @ g.T
            return s.view(len(x), len(self.seeds), n_per).amax(-1)

        return self._report(sets, score, tta)


def print_table(res: dict) -> None:
    for s in ("synthetic", "real"):
        if s not in res:
            continue
        for g, m in res[s].items():
            if m.get("n"):
                print(f"  {s:9s} {g:16s} n={m['n']:5d} top1={m['top1']:.3f} top3={m['top3']:.3f} "
                      f"top10={m['top10']:.3f} MRR={m['mrr']:.3f}")
    for d in res.get("real_detail", []):
        print(f"  real: {d['filename']} seed {d['seed']}: rang {d['rank']}, top3 {d['top3']} ({d['crop_source']})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluering (syntetisk val + real test)")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--set", default="both", choices=["synthetic", "real", "both"])
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--no-detector", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ablations", action="store_true", help="Fase 5: alle ablationer → artifacts/eval/summary.md")
    ap.add_argument("--n-screens", type=int, default=150)
    ap.add_argument("--rerank-n", type=int, default=30, help="syntetiske queries pr. tilstand til re-rank-ablation")
    args = ap.parse_args()
    if args.ablations:
        from chseed.eval.ablations import run_ablations
        cfg = load_config(args.config)
        p = run_ablations(cfg, Path(args.ckpt or cfg.artifacts / "ckpt" / "best.pt"), args.n_screens, args.rerank_n)
        print(p.read_text(encoding="utf-8"))
        return
    from chseed.model.embedder import pick_device
    device = pick_device()
    sets = ("synthetic", "real") if args.set == "both" else (args.set,)
    tta = not args.no_tta
    if args.baseline:
        cfg = load_config(args.config, args.profile)
        res = Evaluator(cfg, device, use_detector=not args.no_detector).evaluate_baseline(sets, tta)
        name = args.out or "baseline"
    else:
        if not args.ckpt:
            ap.error("--ckpt eller --baseline kræves")
        from chseed.model.train import load_model
        model, head, cfg, _ = load_model(args.ckpt, device)
        tta = (not args.no_tta) and cfg.retrieval.tta_flip
        res = Evaluator(cfg, device, use_detector=not args.no_detector).evaluate_finetuned(model, head, sets, tta)
        name = args.out or "finetuned"
    res["settings"] = {"tta": tta, "detector": not args.no_detector, "input_size": cfg.model.input_size,
                       "profile": cfg.profile, "ckpt": args.ckpt}
    out = cfg.artifacts / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print_table(res)
    print(f"Skrev {out / f'{name}.json'}")


if __name__ == "__main__":
    main()

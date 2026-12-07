"""Evaluering på syntetisk val og real test (alle skins).

    chseed-eval --ckpt artifacts/ckpt/best.pt --set synthetic|real|both [--no-tta] [--no-detector]
    chseed-eval --baseline [--profile low]          # Fase 3a: zero-shot DINOv2

En klasse er (skin, seed). Pr. query måles:
  rang      af den korrekte klasse blandt alle klasser (top-1/3/10, MRR)
  item_acc  om skinnet med højeste klassescore er det rigtige
  top3_given_item  top-3 blandt det rigtige skins seeds (= svaret, når skinnet er valgt rigtigt)
Fine-tuned: score pr. klasse = ArcFace-cosinus (max over sub-centre), evt. med flip-TTA max.
Baseline:   frossen DINOv2 (CLS ⊕ mean-patch), galleri = imprint-sættet (2 syntetiske queries pr.
            klasse), score = max cos-sim over klassens galleri-poster.
Billederne streames i batches (val-sættet er for stort til at ligge i RAM).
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
from chseed.data.dataset import catalog_classes
from chseed.eval.metrics import grouped_multi
from chseed.eval.synthetic_val import build_imprint_set, build_synthetic_val, load_images, read_index
from chseed.io import letterbox, load_rgb


class Evaluator:
    def __init__(self, cfg: Config, device: torch.device, use_detector: bool | None = None,
                 classes: list[tuple[str, int]] | None = None):
        self.cfg, self.device = cfg, device
        self.use_detector = cfg.detector.enabled if use_detector is None else use_detector
        self.classes = [tuple(c) for c in (classes or catalog_classes(cfg))]
        self.idx = {c: i for i, c in enumerate(self.classes)}
        self.item_ids = [it.id for it in cfg.items.items]
        ii = {it: k for k, it in enumerate(self.item_ids)}
        self.item_of = torch.tensor([ii[c[0]] for c in self.classes], device=device)
        self._syn = None
        self._real = None

    # ------------------------------------------------------------------ data
    def synthetic(self) -> tuple[list[Path], np.ndarray, list[str], list[str]]:
        """(stier, labels, tilstande, skins) for det syntetiske val-sæt."""
        if self._syn is None:
            rows = read_index(build_synthetic_val(self.cfg))
            self._syn = ([r["path"] for r in rows], np.array([self.idx[(r["item"], r["seed"])] for r in rows]),
                         [r["mode"] for r in rows], [r["item"] for r in rows])
        return self._syn

    def real(self):
        if self._real is None:
            rt = self.cfg.resolve(self.cfg.data.real_test_dir)
            with open(rt / "labels.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            det = None
            if self.use_detector:
                from chseed.retrieval.detect import WeaponDetector
                det = WeaponDetector(self.cfg.detector, str(self.device))
            from chseed.retrieval.detect import query_crop
            imgs, labels, meta = [], [], []
            for r in rows:
                r["item"] = r.get("item") or "ak-47"
                crop, info = query_crop(load_rgb(rt / "images" / r["filename"]), det)
                imgs.append(letterbox(crop, self.cfg.model.input_size))
                labels.append(self.idx[(r["item"], int(r["seed"]))])
                meta.append({**r, **info})
            del det
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._real = (np.stack(imgs), np.array(labels), meta)
        return self._real

    # --------------------------------------------------------------- scoring
    @torch.no_grad()
    def _batch_scores(self, fn, x_np: np.ndarray, tta: bool) -> torch.Tensor:
        x = torch.from_numpy(x_np).permute(0, 3, 1, 2).to(self.device)
        amp = self.device.type == "cuda"
        outs = []
        for xi in ([x, x.flip(-1)] if tta else [x]):
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                outs.append(fn(xi).float())
        return torch.stack(outs).amax(0)

    @torch.no_grad()
    def score_stream(self, fn, batches, labels: np.ndarray, tta: bool, keep_top: int = 3) -> dict:
        """Kør fn over batches (iterator af N×S×S×3 uint8) → rang, skin-korrekthed, top-klasser."""
        ranks, item_ok, r_item, tops, n = [], [], [], [], 0
        n_items = len(self.item_ids)
        for x in batches:
            s = self._batch_scores(fn, x, tta)
            y = torch.from_numpy(labels[n:n + len(x)]).to(self.device)
            n += len(x)
            true = s.gather(1, y[:, None])
            ranks.append((s > true).sum(1))
            iscore = torch.full((len(x), n_items), -torch.inf, device=self.device)
            iscore = iscore.scatter_reduce(1, self.item_of.expand(len(x), -1), s, "amax")
            ty = self.item_of[y]
            item_ok.append(iscore.argmax(1) == ty)
            same = self.item_of[None, :] == ty[:, None]
            r_item.append(((s > true) & same).sum(1))
            tops.append(s.topk(keep_top, dim=1).indices)
        cat = lambda t: torch.cat(t).cpu().numpy()  # noqa: E731
        return {"rank": cat(ranks), "item_ok": cat(item_ok), "rank_in_item": cat(r_item), "top": cat(tops)}

    def _batches(self, paths: list[Path], bs: int = 128):
        for i in range(0, len(paths), bs):
            yield load_images(paths[i:i + bs])

    def _report(self, sets, score_fn, tta: bool) -> dict:
        res = {}
        if "synthetic" in sets:
            paths, y, modes, items = self.synthetic()
            o = self.score_stream(score_fn, self._batches(paths), y, tta)
            res["synthetic"] = grouped_multi(o["rank"], o["item_ok"], o["rank_in_item"], modes)
            res["synthetic_by_item"] = grouped_multi(o["rank"], o["item_ok"], o["rank_in_item"], items)
            res["synthetic_by_item"].pop("all")
        if "real" in sets:
            imgs, y, meta = self.real()
            o = self.score_stream(score_fn, (imgs[i:i + 64] for i in range(0, len(imgs), 64)), y, tta)
            res["real"] = grouped_multi(o["rank"], o["item_ok"], o["rank_in_item"], [m["mode"] for m in meta])
            res["real_detail"] = [{"filename": m["filename"], "item": m["item"], "seed": int(m["seed"]),
                                   "rank": int(rk) + 1, "item_correct": bool(ok),
                                   "top3": [list(self.classes[j]) for j in top], "crop": m["box"],
                                   "crop_source": m["source"]}
                                  for m, rk, ok, top in zip(meta, o["rank"], o["item_ok"], o["top"])]
        return res

    def evaluate_finetuned(self, model, head, sets=("synthetic", "real"), tta: bool = True) -> dict:
        return self._report(sets, lambda x: head.cosine(model(x)), tta)

    def evaluate_baseline(self, sets=("synthetic", "real"), tta: bool = True) -> dict:
        from chseed.model.embedder import Embedder
        cfg = self.cfg
        model = Embedder(cfg.model.backbone, cfg.model.embed_dim, cfg.model.input_size, pretrained=True).to(self.device).eval()
        feat = lambda x: F.normalize(model.features(x).float(), dim=1)  # noqa: E731
        rows = read_index(build_imprint_set(cfg))
        rows.sort(key=lambda r: (self.idx[(r["item"], r["seed"])], r["file"]))
        n_per = len(rows) // len(self.classes)
        g = []
        with torch.no_grad():
            for x in self._batches([r["path"] for r in rows]):
                g.append(self._batch_scores(feat, x, tta=False).half())
        g = torch.cat(g)

        def score(x):
            s = feat(x).half() @ g.T
            return s.view(len(x), len(self.classes), n_per).amax(-1).float()

        return self._report(sets, score, tta)


def print_table(res: dict) -> None:
    for s in ("synthetic", "real", "synthetic_by_item"):
        for g, m in res.get(s, {}).items():
            if m.get("n"):
                print(f"  {s:9s} {g:16s} n={m['n']:5d} skin={m['item_acc']:.3f} top1={m['top1']:.3f} "
                      f"top3={m['top3']:.3f} top3|skin={m['top3_given_item']:.3f} MRR={m['mrr']:.3f}")
    for d in res.get("real_detail", []):
        print(f"  real: {d['filename']} {d['item']} seed {d['seed']}: rang {d['rank']}, top3 {d['top3']} "
              f"({d['crop_source']})")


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
    ap.add_argument("--ablations", action="store_true", help="Fase 5: ablationer → artifacts/eval/summary.md")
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
        model, head, cfg, classes = load_model(args.ckpt, device)
        tta = (not args.no_tta) and cfg.retrieval.tta_flip
        res = Evaluator(cfg, device, use_detector=not args.no_detector, classes=classes).evaluate_finetuned(
            model, head, sets, tta)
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

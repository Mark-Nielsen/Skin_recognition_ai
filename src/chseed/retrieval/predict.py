"""Fase 6 – inferens-pipeline (alle skins).

    chseed-predict --image <sti> [--item karambit] [--ckpt ...]   # debug: printer skin + top-3

1. Klassifikation: embed query (+ vandret spejlet query, hvis tta_flip). Logit pr. klasse
   (skin, seed) = max over sub-centre (· s), derefter max over TTA-varianter.
2. Skin: score pr. skin = højeste logit blandt skinnets klasser; p(skin) = softmax(score / T_item).
   Det mest sandsynlige skin vælges – eller det skin, brugeren har valgt (`item`).
3. Seeds: top K klasser inden for skinnet; valgfri re-ranking (inliers mod referencerne):
   final[s] = z(logit[s]) + β·log1p(inliers[s]), z standardiseret over de K kandidater.
4. p = softmax(final / T) over K ("relativ sikkerhed").
5. low_confidence, hvis top-1 p < conf_threshold, top-1 logit < kalibreret 5.-percentil eller
   p(skin) < item_conf_threshold.
Index (meta.json) skal matche checkpointets hash – ellers nægter inferens at starte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch

from chseed.config import Config, load_config
from chseed.io import letterbox, load_rgb

ITEM_CONF_THRESHOLD = 0.5


class IndexMismatchError(RuntimeError):
    pass


class UnknownItemError(ValueError):
    pass


def ckpt_hash(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def combine(logits_k: np.ndarray, inliers_k: np.ndarray | None, beta: float) -> np.ndarray:
    """final = z(logit) + β·log1p(inliers) over de K kandidater (sidste akse)."""
    f = zscore(logits_k)
    if inliers_k is not None and beta:
        f = f + beta * np.log1p(inliers_k)
    return f


def item_scores(logits: np.ndarray, item_of: np.ndarray, n_items: int) -> np.ndarray:
    """N×C logits → N×n_items (max over hvert skins klasser)."""
    out = np.full((logits.shape[0], n_items), -np.inf, np.float32)
    for k in range(n_items):
        m = item_of == k
        if m.any():
            out[:, k] = logits[:, m].max(1)
    return out


class Predictor:
    """Model + index loades én gang. Thread-safe via én lock omkring GPU-arbejdet."""

    def __init__(self, cfg: Config, ckpt: Path | str, index_dir: Path | str | None = None,
                 device: torch.device | None = None, use_detector: bool | None = None,
                 rerank: bool | None = None, tta: bool | None = None):
        from chseed.model.embedder import pick_device
        from chseed.model.train import load_model

        self.cfg = cfg
        self.device = device or pick_device()
        index_dir = Path(index_dir) if index_dir else cfg.artifacts / "index"
        meta_p = index_dir / "meta.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"{meta_p} mangler – kør chseed-build-index")
        self.meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.ckpt_hash = ckpt_hash(ckpt)
        if self.meta["ckpt_hash"] != self.ckpt_hash:
            raise IndexMismatchError(f"Index ({self.meta['ckpt_hash']}) passer ikke til checkpoint ({self.ckpt_hash}) "
                                     "– kør chseed-build-index igen")
        self.model, self.head, self.model_cfg, self.classes = load_model(ckpt, self.device)
        cat = self.model_cfg.items
        self.item_ids = [it.id for it in cat.items]
        ii = {it: k for k, it in enumerate(self.item_ids)}
        self.item_of = np.array([ii[c[0]] for c in self.classes])
        self.items = [{"id": it.id, "name": cat.display_name(it.id), "kind": it.kind,
                       "views": list(cat.kinds[it.kind].display_views)} for it in cat.items]
        self.input_size = self.model_cfg.model.input_size
        self.k = cfg.retrieval.k
        self.tta = cfg.retrieval.tta_flip if tta is None else tta
        use_det = cfg.detector.enabled if use_detector is None else use_detector
        self.detector = None
        if use_det:
            from chseed.retrieval.detect import WeaponDetector
            self.detector = WeaponDetector(cfg.detector, str(self.device))
        self.rerank_on = (cfg.retrieval.rerank.enabled if rerank is None else rerank) and self.meta.get("beta", 0) > 0
        self.reranker = None
        if self.rerank_on:
            from chseed.retrieval.rerank import Reranker
            self.reranker = Reranker(cfg, index_dir, self.device)
        self.lock = threading.Lock()

    # --------------------------------------------------------------- klassifikation
    @torch.no_grad()
    def logits(self, imgs: np.ndarray) -> np.ndarray:
        """N×S×S×3 uint8 → N×C logits (cos·s, max over sub-centre og TTA)."""
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(self.device)
        amp = self.device.type == "cuda"
        outs = []
        for xi in ([x, x.flip(-1)] if self.tta else [x]):
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                outs.append(self.head.cosine(self.model(xi)).float())
        return (torch.stack(outs).amax(0) * self.head.s).cpu().numpy()

    def warmup(self) -> None:
        """Load detektor og kør én dummy-forudsigelse (første kald er langsomt på GPU)."""
        self.predict(np.full((720, 1280, 3), 128, np.uint8))

    def item_info(self, k: int, p: float) -> dict:
        it = self.items[k]
        return {"id": it["id"], "name": it["name"], "probability": round(float(p), 4)}

    def predict(self, rgb: np.ndarray, crop: tuple[int, int, int, int] | None = None, item: str | None = None) -> dict:
        from chseed.retrieval.detect import query_crop

        if item is not None and item not in self.item_ids:
            raise UnknownItemError(item)
        t0 = time.perf_counter()
        timing = {}
        with self.lock:
            q, info = query_crop(rgb, self.detector, crop)
            timing["detect"] = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            lg = self.logits(letterbox(q, self.input_size)[None])[0]
            iscore = item_scores(lg[None], self.item_of, len(self.item_ids))[0]
            ip = softmax(iscore / self.meta.get("item_temperature", 1.0))
            k_item = self.item_ids.index(item) if item is not None else int(np.argmax(ip))
            idx = np.nonzero(self.item_of == k_item)[0]
            cand = idx[np.argsort(-lg[idx])[: self.k]]
            timing["classify"] = (time.perf_counter() - t1) * 1000
            t2 = time.perf_counter()
            inl, views = None, [None] * len(cand)
            if self.reranker is not None:
                inl, views = self.reranker.inliers(q, self.item_ids[k_item], [self.classes[i][1] for i in cand])
            timing["rerank"] = (time.perf_counter() - t2) * 1000
        final = combine(lg[cand], inl, self.meta.get("beta", 0.0))
        p = softmax(final / self.meta.get("temperature", 1.0))
        order = np.argsort(-final)
        top1 = order[0]
        low = bool(p[top1] < self.cfg.web.conf_threshold or lg[cand[top1]] < self.meta.get("logit_p5", -np.inf)
                   or ip[k_item] < ITEM_CONF_THRESHOLD)
        it = self.items[k_item]
        results = []
        for r, j in enumerate(order[:3]):
            s = int(self.classes[cand[j]][1])
            results.append({
                "rank": r + 1, "seed": s, "probability": round(float(p[j]), 4),
                "matched_view": views[j], "score": round(float(final[j]), 4),
                "inliers": int(inl[j]) if inl is not None else None,
                "reference_urls": {v: f"/api/reference/{it['id']}/{v}/{s}" for v in it["views"]},
            })
        x, y, w, h = info["box"]
        timing["total"] = (time.perf_counter() - t0) * 1000
        return {"item": self.item_info(k_item, ip[k_item]), "item_forced": item is not None,
                "item_candidates": [self.item_info(k, ip[k]) for k in np.argsort(-ip)[:3]],
                "results": results, "crop_used": {"x": x, "y": y, "w": w, "h": h}, "auto_crop": info["auto_crop"],
                "low_confidence": low, "timing_ms": {k: round(v, 1) for k, v in timing.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Debug: forudsig skin og top-3 seeds for ét billede")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--image", required=True)
    ap.add_argument("--item", default=None, help="tving et bestemt skin (id fra configs/items.yaml)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-detector", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ckpt = args.ckpt or cfg.artifacts / "ckpt" / "best.pt"
    pred = Predictor(cfg, ckpt, use_detector=False if args.no_detector else None,
                     rerank=False if args.no_rerank else None)
    res = pred.predict(load_rgb(args.image), item=args.item)
    print(f"skin: {res['item']['name']} (p={res['item']['probability']:.2f})  kandidater: "
          + ", ".join(f"{c['id']} {c['probability']:.2f}" for c in res["item_candidates"]))
    for r in res["results"]:
        print(f"#{r['rank']}: seed {r['seed']}  p={r['probability']:.2f}  view={r['matched_view']}  inliers={r['inliers']}")
    print(f"crop={res['crop_used']} auto_crop={res['auto_crop']} low_confidence={res['low_confidence']}")
    print(f"tid (ms): {res['timing_ms']}")


if __name__ == "__main__":
    main()

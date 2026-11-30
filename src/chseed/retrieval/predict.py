"""Fase 6 – inferens-pipeline.

    chseed-predict --config configs/default.yaml --image <sti> [--ckpt ...]   # debug: printer top-3

1. Klassifikation: embed query (+ vandret spejlet query, hvis tta_flip). Logit pr. seed =
   max over sub-centre (· s), derefter max over TTA-varianter. Top K kandidater.
2. Re-ranking (valgfri): inliers mod kandidaternes Front/Back/Top-referencer.
   final[s] = z(logit[s]) + β·log1p(inliers[s]), z standardiseret over de K kandidater.
3. p = softmax(final / T) over K ("relativ sikkerhed").
4. low_confidence, hvis top-1 p < conf_threshold eller top-1 logit < kalibreret 5.-percentil.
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

VIEWS = ("front", "back", "top")


class IndexMismatchError(RuntimeError):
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
        self.model, self.head, self.model_cfg, self.seeds = load_model(ckpt, self.device)
        self.input_size = self.model_cfg.model.input_size
        self.k = min(cfg.retrieval.k, len(self.seeds))
        self.tta = cfg.retrieval.tta_flip if tta is None else tta
        use_det = cfg.detector.enabled if use_detector is None else use_detector
        self.detector = None
        if use_det:
            from chseed.retrieval.detect import RifleDetector
            self.detector = RifleDetector(cfg.detector, str(self.device))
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

    def predict(self, rgb: np.ndarray, crop: tuple[int, int, int, int] | None = None) -> dict:
        from chseed.retrieval.detect import query_crop

        t0 = time.perf_counter()
        timing = {}
        with self.lock:
            q, info = query_crop(rgb, self.detector, crop)
            timing["detect"] = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            lg = self.logits(letterbox(q, self.input_size)[None])[0]
            cand = np.argsort(-lg)[: self.k]
            timing["classify"] = (time.perf_counter() - t1) * 1000
            t2 = time.perf_counter()
            inl, views = None, [None] * len(cand)
            if self.reranker is not None:
                inl, views = self.reranker.inliers(q, [self.seeds[i] for i in cand])
            timing["rerank"] = (time.perf_counter() - t2) * 1000
        final = combine(lg[cand], inl, self.meta.get("beta", 0.0))
        p = softmax(final / self.meta.get("temperature", 1.0))
        order = np.argsort(-final)
        top1 = order[0]
        low = bool(p[top1] < self.cfg.web.conf_threshold or lg[cand[top1]] < self.meta.get("logit_p5", -np.inf))
        results = []
        for r, j in enumerate(order[:3]):
            s = int(self.seeds[cand[j]])
            results.append({
                "rank": r + 1, "seed": s, "probability": round(float(p[j]), 4),
                "matched_view": views[j], "score": round(float(final[j]), 4),
                "inliers": int(inl[j]) if inl is not None else None,
                "reference_urls": {v: f"/api/reference/{v}/{s}" for v in VIEWS},
            })
        x, y, w, h = info["box"]
        timing["total"] = (time.perf_counter() - t0) * 1000
        return {"results": results, "crop_used": {"x": x, "y": y, "w": w, "h": h}, "auto_crop": info["auto_crop"],
                "low_confidence": low, "timing_ms": {k: round(v, 1) for k, v in timing.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Debug: forudsig top-3 seeds for ét billede")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-detector", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ckpt = args.ckpt or cfg.artifacts / "ckpt" / "best.pt"
    pred = Predictor(cfg, ckpt, use_detector=False if args.no_detector else None,
                     rerank=False if args.no_rerank else None)
    res = pred.predict(load_rgb(args.image))
    for r in res["results"]:
        print(f"#{r['rank']}: seed {r['seed']}  p={r['probability']:.2f}  view={r['matched_view']}  inliers={r['inliers']}")
    print(f"crop={res['crop_used']} auto_crop={res['auto_crop']} low_confidence={res['low_confidence']}")
    print(f"tid (ms): {res['timing_ms']}")


if __name__ == "__main__":
    main()

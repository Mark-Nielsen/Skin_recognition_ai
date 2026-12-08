"""Fase 6 – inferens: router → specialist.

    chseed-predict --image <sti>                 # auto: routeren vælger specialisten
    chseed-predict --image <sti> --item karambit # brug Karambit-specialisten direkte

1. Router (kun når intet skin er valgt): detektor-crop med routerens prompt ("a weapon.") →
   DINOv2-B-klassifikator → p(skin) = softmax(logits / T_router). Det mest sandsynlige skin vælges.
2. Specialist for skinnet: detektor-crop med skinnets egen prompt ("a rifle.", "a knife." …;
   genbruges, hvis prompten er den samme) → embedding → logit pr. seed (cos·s, max over sub-centre,
   evt. flip-TTA) → top K → z-score → p = softmax(z / T) ("relativ sikkerhed").
3. low_confidence, hvis top-1 p < conf_threshold, top-1 logit < kalibreret 5.-percentil eller
   p(skin) < ITEM_CONF_THRESHOLD (kun når routeren valgte).
En brugers crop bruges af både router og specialist. Har skinnet ingen specialist endnu, returneres
skinnet uden seeds (specialist_available=False). Specialisternes index.json skal matche
checkpointets hash – ellers loades specialisten ikke.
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


class SpecialistMissingError(ValueError):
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


class Specialist:
    """Seed-model for ét skin + dens kalibrering (artifacts/specialists/<skin>/)."""

    def __init__(self, cfg: Config, item: str, device: torch.device, tta: bool | None = None):
        from chseed.model.train import load_model
        d = cfg.specialist_dir(item)
        meta_p = d / "index.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"{meta_p} mangler – kør chseed-build-index --item {item}")
        self.meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.ckpt_hash = ckpt_hash(d / "best.pt")
        if self.meta["ckpt_hash"] != self.ckpt_hash:
            raise IndexMismatchError(f"{item}: index ({self.meta['ckpt_hash']}) passer ikke til checkpoint "
                                     f"({self.ckpt_hash}) – kør chseed-build-index --item {item}")
        self.item, self.device = item, device
        self.model, self.head, mcfg, classes = load_model(d / "best.pt", device)
        self.seeds = np.array([s for _, s in classes])
        self.input_size = mcfg.model.input_size
        self.k = min(self.meta.get("k", cfg.retrieval.k), len(self.seeds))
        self.tta = cfg.retrieval.tta_flip if tta is None else tta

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

    def top(self, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """→ (seeds i rækkefølge, p, final-score, top-1-logit) over de K bedste kandidater."""
        lg = self.logits(letterbox(crop, self.input_size)[None])[0]
        cand = np.argsort(-lg)[: self.k]
        final = combine(lg[cand], None, 0.0)
        p = softmax(final / self.meta.get("temperature", 1.0))
        order = np.argsort(-final)
        return self.seeds[cand[order]], p[order], final[order], float(lg[cand[order[0]]])


class Predictor:
    """Router + specialister. Loades én gang (specialister lazy); thread-safe via én lock."""

    def __init__(self, cfg: Config, device: torch.device | None = None, use_detector: bool | None = None,
                 tta: bool | None = None):
        from chseed.model.embedder import pick_device
        self.cfg = cfg
        self.device = device or pick_device()
        self.tta = tta
        cat = cfg.items
        rp = cfg.router_dir / "router.pt"
        if not rp.exists():
            raise FileNotFoundError(f"{rp} mangler – kør chseed-train-router")
        from chseed.model.router import load_router
        self.router, self.router_meta = load_router(rp, self.device)
        self.ckpt_hash = ckpt_hash(rp)
        self.router_items = self.router_meta["items"]
        unknown = set(self.router_items) - {it.id for it in cat.items}
        if unknown:
            raise RuntimeError(f"Routeren kender skins, der ikke er i kataloget: {sorted(unknown)}")
        self.item_ids = [it.id for it in cat.items]
        self.items = [{"id": it.id, "name": cat.display_name(it.id), "kind": it.kind,
                       "views": list(cat.kinds[it.kind].display_views),
                       "available": (cfg.specialist_dir(it.id) / "best.pt").exists()
                       and (cfg.specialist_dir(it.id) / "index.json").exists()} for it in cat.items]
        self._by_id = {it["id"]: it for it in self.items}
        use_det = cfg.detector.enabled if use_detector is None else use_detector
        self.detector = None
        if use_det:
            from chseed.retrieval.detect import WeaponDetector
            self.detector = WeaponDetector(cfg.detector, str(self.device))
        self._spec: dict[str, Specialist] = {}
        self.lock = threading.Lock()

    @property
    def n_specialists(self) -> int:
        return sum(it["available"] for it in self.items)

    def specialist(self, item: str) -> Specialist:
        if item not in self._spec:
            self._spec[item] = Specialist(self.cfg, item, self.device, self.tta)
        return self._spec[item]

    @torch.no_grad()
    def route(self, crop: np.ndarray) -> np.ndarray:
        """→ p(skin) i katalogets rækkefølge (skins, routeren ikke kender, får 0)."""
        x = torch.from_numpy(letterbox(crop, self.router_meta["input_size"])[None]).permute(0, 3, 1, 2).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            lg = self.router(x).float().cpu().numpy()[0]
        pr = softmax(lg / self.router_meta.get("temperature", 1.0))
        p = np.zeros(len(self.item_ids))
        for j, it in enumerate(self.router_items):
            p[self.item_ids.index(it)] = pr[j]
        return p

    def warmup(self) -> None:
        """Load detektor, router og alle specialister, og kør én dummy-forudsigelse pr. specialist."""
        img = np.full((720, 1280, 3), 128, np.uint8)
        self.predict(img)
        for it in self.items:
            if it["available"]:
                self.predict(img, item=it["id"])

    def item_info(self, item: str, p: float | None) -> dict:
        it = self._by_id[item]
        return {"id": item, "name": it["name"], "probability": None if p is None else round(float(p), 4)}

    def predict(self, rgb: np.ndarray, crop: tuple[int, int, int, int] | None = None, item: str | None = None) -> dict:
        from chseed.retrieval.detect import query_crop

        if item is not None and item not in self._by_id:
            raise UnknownItemError(item)
        if item is not None and not self._by_id[item]["available"]:
            raise SpecialistMissingError(item)
        t0 = time.perf_counter()
        timing = {"detect": 0.0, "route": 0.0, "classify": 0.0}
        router_prompt = self.cfg.detector.prompt
        crops: dict[str, tuple[np.ndarray, dict]] = {}

        def get_crop(prompt: str):
            if crop is not None:
                prompt = "user"
            if prompt not in crops:
                t = time.perf_counter()
                crops[prompt] = query_crop(rgb, self.detector, crop, prompt=None if prompt == "user" else prompt)
                timing["detect"] += (time.perf_counter() - t) * 1000
            return crops[prompt]

        with self.lock:
            ip = None
            if item is None:
                q, _ = get_crop(router_prompt)
                t = time.perf_counter()
                ip = self.route(q)
                timing["route"] = (time.perf_counter() - t) * 1000
                item = self.item_ids[int(np.argmax(ip))]
                forced = False
            else:
                forced = True
            it = self._by_id[item]
            results, low, info = [], False, None
            if it["available"]:
                q, info = get_crop(self.cfg.items.kind(item).detect_prompt)
                t = time.perf_counter()
                spec = self.specialist(item)
                seeds, p, final, top_logit = spec.top(q)
                timing["classify"] = (time.perf_counter() - t) * 1000
                low = bool(p[0] < self.cfg.web.conf_threshold or top_logit < spec.meta.get("logit_p5", -np.inf))
                for r in range(min(3, len(seeds))):
                    s = int(seeds[r])
                    results.append({
                        "rank": r + 1, "seed": s, "probability": round(float(p[r]), 4), "matched_view": None,
                        "score": round(float(final[r]), 4), "inliers": None,
                        "reference_urls": {v: f"/api/reference/{item}/{v}/{s}" for v in it["views"]},
                    })
            else:
                info = next(iter(crops.values()))[1]
        if ip is not None and ip[self.item_ids.index(item)] < ITEM_CONF_THRESHOLD:
            low = True
        x, y, w, h = info["box"]
        timing["total"] = (time.perf_counter() - t0) * 1000
        cands = [] if ip is None else [self.item_info(self.item_ids[k], ip[k]) for k in np.argsort(-ip)[:3]]
        return {"item": self.item_info(item, None if ip is None else ip[self.item_ids.index(item)]),
                "item_forced": forced, "item_candidates": cands,
                "specialist": item if it["available"] else None, "specialist_available": it["available"],
                "results": results, "crop_used": {"x": x, "y": y, "w": w, "h": h}, "auto_crop": info["auto_crop"],
                "low_confidence": low, "timing_ms": {k: round(v, 1) for k, v in timing.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Debug: forudsig skin og top-3 seeds for ét billede")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--image", required=True)
    ap.add_argument("--item", default=None, help="brug specialisten for dette skin (id fra configs/items.yaml)")
    ap.add_argument("--no-detector", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pred = Predictor(cfg, use_detector=False if args.no_detector else None)
    try:
        res = pred.predict(load_rgb(args.image), item=args.item)
    except UnknownItemError:
        raise SystemExit(f"Ukendt skin: {args.item} (se configs/items.yaml)")
    except SpecialistMissingError:
        raise SystemExit(f"Der er ingen specialist for {args.item} endnu – kør chseed-train --profile low --item {args.item}")
    p = res["item"]["probability"]
    print(f"skin: {res['item']['name']} ({'valgt' if res['item_forced'] else f'p={p:.2f}'})" +
          ("  router: " + ", ".join(f"{c['id']} {c['probability']:.2f}" for c in res["item_candidates"])
           if res["item_candidates"] else ""))
    if not res["specialist_available"]:
        print("ingen specialist for dette skin endnu")
    for r in res["results"]:
        print(f"#{r['rank']}: seed {r['seed']}  p={r['probability']:.2f}")
    print(f"crop={res['crop_used']} auto_crop={res['auto_crop']} low_confidence={res['low_confidence']}")
    print(f"tid (ms): {res['timing_ms']}")


if __name__ == "__main__":
    main()

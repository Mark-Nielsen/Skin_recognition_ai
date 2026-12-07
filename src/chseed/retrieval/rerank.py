"""Fase 6 – re-ranking med lokal feature matching (inden for ét skin).

Query-crop skaleres til længste side ≈ 1024 og matches mod hver kandidats referencer
(alle views, skinnet har) separat (DISK + LightGlue, alternativt LoFTR). Pr. view estimeres en homografi
(USAC_MAGSAC, 3 px), og der tælles KUN inliers, hvis referencepunkt ligger i referencens
informationsmaske. inliers[s] = sum over views.

Referencefeatures kan precomputes (maks `max_kp_ref` pr. reference inden for
informationsmasken, fp16, memory-mapped, `local_features/<skin>/`) eller beregnes on the fly.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from chseed.config import Config
from chseed.data.refs import RefBank, refs_dir
QUERY_SIDE = 1024
MIN_MATCHES = 8


def _gray_bg(rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3] * a + 128 * (1 - a)).astype(np.uint8)


class Reranker:
    def __init__(self, cfg: Config, index_dir: Path | str, device: torch.device, matcher: str | None = None):
        import kornia.feature as KF

        rr = cfg.retrieval.rerank
        self.cfg = cfg
        self.device = device
        self.matcher = matcher or rr.matcher
        self.max_kp_q, self.max_kp_r = rr.max_kp_query, rr.max_kp_ref
        self.use_cache = self.matcher == "lightglue" and rr.cache == "precomputed"
        self.cdir = Path(index_dir) / "local_features"
        self.banks: dict[str, RefBank] = {}
        self.caches: dict[str, dict | None] = {}
        if self.matcher == "lightglue":
            self.disk = KF.DISK.from_pretrained("depth").to(device).eval()
            self.lg = KF.LightGlueMatcher("disk", params={"flash": False}).to(device).eval()
        else:
            self.loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()

    def bank(self, item: str) -> RefBank:
        if item not in self.banks:
            self.banks[item] = RefBank(refs_dir(self.cfg.artifacts, item))
        return self.banks[item]

    def info(self, item: str, view: str) -> np.ndarray:
        return self.bank(item).masks(view)[1]

    def cache(self, item: str) -> dict | None:
        if item not in self.caches:
            d = self.cdir / item
            c = None
            if self.use_cache and (d / "meta.json").exists():
                m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                shape = (len(m["views"]), len(m["seeds"]), m["max_kp"])
                c = {"views": m["views"], "row": {s: i for i, s in enumerate(m["seeds"])},
                     "kp": np.memmap(d / "kp.f16", np.float16, "r", shape=shape + (2,)),
                     "desc": np.memmap(d / "desc.f16", np.float16, "r", shape=shape + (128,)),
                     "n": np.memmap(d / "n.i16", np.int16, "r", shape=shape[:2])}
            self.caches[item] = c
        return self.caches[item]

    # ------------------------------------------------------------------ features
    @torch.no_grad()
    def _disk(self, rgb: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(self.device)
        f = self.disk(x, n=n, pad_if_not_divisible=True)[0]
        return (f.keypoints.float().cpu().numpy(), f.descriptors.float().cpu().numpy(),
                f.detection_scores.float().cpu().numpy())

    def ref_features_compute(self, item: str, view: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """DISK på referencen (grå baggrund); behold de bedste max_kp_ref inden for informationsmasken."""
        kp, desc, sc = self._disk(_gray_bg(self.bank(item).rgba(view, seed)), 4 * self.max_kp_r)
        info = self.info(item, view)
        xi = np.clip(kp[:, 0].round().astype(int), 0, info.shape[1] - 1)
        yi = np.clip(kp[:, 1].round().astype(int), 0, info.shape[0] - 1)
        keep = np.nonzero(info[yi, xi])[0]
        keep = keep[np.argsort(-sc[keep])][: self.max_kp_r]
        return kp[keep], desc[keep]

    def ref_features(self, item: str, view: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        c = self.cache(item)
        if c is not None and seed in c["row"]:
            v, r = c["views"].index(view), c["row"][seed]
            n = int(c["n"][v, r])
            return (np.asarray(c["kp"][v, r, :n], np.float32), np.asarray(c["desc"][v, r, :n], np.float32))
        return self.ref_features_compute(item, view, seed)

    def precompute(self, items: list[str]) -> dict:
        """Skriv precomputed referencefeatures (fp16, memmap) pr. skin. Returnerer størrelser."""
        total = 0
        for item in items:
            b = self.bank(item)
            d = self.cdir / item
            d.mkdir(parents=True, exist_ok=True)
            views = [v for v in b.views if all(b.has(v, s) for s in b.seeds)]
            shape = (len(views), len(b.seeds), self.max_kp_r)
            kp = np.memmap(d / "kp.f16", np.float16, "w+", shape=shape + (2,))
            desc = np.memmap(d / "desc.f16", np.float16, "w+", shape=shape + (128,))
            cnt = np.memmap(d / "n.i16", np.int16, "w+", shape=shape[:2])
            for vi, v in enumerate(views):
                for r, s in enumerate(b.seeds):
                    k, dd = self.ref_features_compute(item, v, s)
                    kp[vi, r, :len(k)] = k
                    desc[vi, r, :len(dd)] = dd
                    cnt[vi, r] = len(k)
            for a in (kp, desc, cnt):
                a.flush()
            (d / "meta.json").write_text(json.dumps({"views": views, "seeds": b.seeds, "max_kp": self.max_kp_r}),
                                         encoding="utf-8")
            total += sum(f.stat().st_size for f in d.iterdir())
            print(f"[index] referencefeatures {item}: {len(views)} views × {len(b.seeds)} seeds", flush=True)
        return {"bytes": total, "gb": round(total / 2**30, 3)}

    # ------------------------------------------------------------------ matching
    def _query(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        s = QUERY_SIDE / max(rgb.shape[:2])
        q = cv2.resize(rgb, (max(8, round(rgb.shape[1] * s)), max(8, round(rgb.shape[0] * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        return q, s

    @torch.no_grad()
    def _match_lightglue(self, qf, rf, hw_q, hw_r) -> tuple[np.ndarray, np.ndarray]:
        import kornia.feature as KF
        (kq, dq), (kr, dr) = qf, rf
        if len(kq) < MIN_MATCHES or len(kr) < MIN_MATCHES:
            return np.zeros((0, 2)), np.zeros((0, 2))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().to(self.device)  # noqa: E731
        lq = KF.laf_from_center_scale_ori(t(kq)[None], torch.ones(1, len(kq), 1, 1, device=self.device))
        lr = KF.laf_from_center_scale_ori(t(kr)[None], torch.ones(1, len(kr), 1, 1, device=self.device))
        _, idx = self.lg(t(dq), t(dr), lq, lr, hw1=hw_q, hw2=hw_r)
        idx = idx.cpu().numpy()
        return kq[idx[:, 0]], kr[idx[:, 1]]

    @torch.no_grad()
    def _match_loftr(self, q: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = lambda im: torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)).float().div(255)[None, None].to(self.device)  # noqa: E731
        out = self.loftr({"image0": g(q), "image1": g(ref)})
        return out["keypoints0"].cpu().numpy(), out["keypoints1"].cpu().numpy()

    def count_inliers(self, pq: np.ndarray, pr: np.ndarray, info: np.ndarray) -> int:
        if len(pq) < MIN_MATCHES:
            return 0
        H, mask = cv2.findHomography(pq.astype(np.float32), pr.astype(np.float32), cv2.USAC_MAGSAC, 3.0)
        if H is None or mask is None:
            return 0
        inl = pr[mask.ravel().astype(bool)]
        xi = np.clip(inl[:, 0].round().astype(int), 0, info.shape[1] - 1)
        yi = np.clip(inl[:, 1].round().astype(int), 0, info.shape[0] - 1)
        return int(info[yi, xi].sum())

    def inliers(self, q_rgb: np.ndarray, item: str, seeds: list[int]) -> tuple[np.ndarray, list[str | None]]:
        """→ (inliers pr. kandidat (sum over views), view med flest inliers eller None)."""
        q, _ = self._query(q_rgb)
        qf = self._disk(q, self.max_kp_q)[:2] if self.matcher == "lightglue" else None
        b = self.bank(item)
        counts, best = np.zeros(len(seeds)), []
        for i, s in enumerate(seeds):
            per = {}
            for v in b.views:
                if not b.has(v, s):
                    continue
                info = self.info(item, v)
                if self.matcher == "lightglue":
                    pq, pr = self._match_lightglue(qf, self.ref_features(item, v, s), q.shape[:2], info.shape)
                else:
                    pq, pr = self._match_loftr(q, _gray_bg(b.rgba(v, s)))
                per[v] = self.count_inliers(pq, pr, info)
            counts[i] = sum(per.values())
            v_best = max(per, key=per.get)
            best.append(v_best if per[v_best] > 0 else None)
        return counts, best

"""Fase 6 – re-ranking med lokal feature matching.

Query-crop skaleres til længste side ≈ 1024 og matches mod hver kandidats Front-, Back- og
Top-reference separat (DISK + LightGlue, alternativt LoFTR). Pr. view estimeres en homografi
(USAC_MAGSAC, 3 px), og der tælles KUN inliers, hvis referencepunkt ligger i referencens
informationsmaske. inliers[s] = sum over views.

Referencefeatures kan precomputes (maks `max_kp_ref` pr. reference inden for
informationsmasken, fp16, memory-mapped) eller beregnes on the fly.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from chseed.config import Config
from chseed.data.refs import RefBank

VIEWS = ("front", "back", "top")
QUERY_SIDE = 1024
MIN_MATCHES = 8


def _gray_bg(rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3] * a + 128 * (1 - a)).astype(np.uint8)


class Reranker:
    def __init__(self, cfg: Config, index_dir: Path | str, device: torch.device, matcher: str | None = None):
        import kornia.feature as KF

        rr = cfg.retrieval.rerank
        self.device = device
        self.matcher = matcher or rr.matcher
        self.max_kp_q, self.max_kp_r = rr.max_kp_query, rr.max_kp_ref
        self.bank = RefBank(cfg.artifacts / "refs")
        self.info = {v: self.bank.masks(v)[1] for v in VIEWS}
        self.row = {s: i for i, s in enumerate(self.bank.seeds)}
        if self.matcher == "lightglue":
            self.disk = KF.DISK.from_pretrained("depth").to(device).eval()
            self.lg = KF.LightGlueMatcher("disk", params={"flash": False}).to(device).eval()
        else:
            self.loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
        self.cache = None
        cdir = Path(index_dir) / "local_features"
        if self.matcher == "lightglue" and rr.cache == "precomputed" and (cdir / "meta.json").exists():
            m = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            shape = (len(VIEWS), m["n_seeds"], m["max_kp"])
            self.cache = {
                "kp": np.memmap(cdir / "kp.f16", np.float16, "r", shape=shape + (2,)),
                "desc": np.memmap(cdir / "desc.f16", np.float16, "r", shape=shape + (128,)),
                "n": np.memmap(cdir / "n.i16", np.int16, "r", shape=shape[:2]),
            }

    # ------------------------------------------------------------------ features
    @torch.no_grad()
    def _disk(self, rgb: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(self.device)
        f = self.disk(x, n=n, pad_if_not_divisible=True)[0]
        return (f.keypoints.float().cpu().numpy(), f.descriptors.float().cpu().numpy(),
                f.detection_scores.float().cpu().numpy())

    def ref_features_compute(self, view: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """DISK på referencen (grå baggrund); behold de bedste max_kp_ref inden for informationsmasken."""
        kp, desc, sc = self._disk(_gray_bg(self.bank.rgba(view, seed)), 4 * self.max_kp_r)
        info = self.info[view]
        xi = np.clip(kp[:, 0].round().astype(int), 0, info.shape[1] - 1)
        yi = np.clip(kp[:, 1].round().astype(int), 0, info.shape[0] - 1)
        keep = np.nonzero(info[yi, xi])[0]
        keep = keep[np.argsort(-sc[keep])][: self.max_kp_r]
        return kp[keep], desc[keep]

    def ref_features(self, view: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        if self.cache is not None:
            v, r = VIEWS.index(view), self.row[seed]
            n = int(self.cache["n"][v, r])
            return (np.asarray(self.cache["kp"][v, r, :n], np.float32),
                    np.asarray(self.cache["desc"][v, r, :n], np.float32))
        return self.ref_features_compute(view, seed)

    def precompute(self, index_dir: Path | str) -> dict:
        """Skriv precomputed referencefeatures (fp16, memmap). Returnerer størrelser."""
        cdir = Path(index_dir) / "local_features"
        cdir.mkdir(parents=True, exist_ok=True)
        ns = len(self.bank.seeds)
        shape = (len(VIEWS), ns, self.max_kp_r)
        kp = np.memmap(cdir / "kp.f16", np.float16, "w+", shape=shape + (2,))
        desc = np.memmap(cdir / "desc.f16", np.float16, "w+", shape=shape + (128,))
        cnt = np.memmap(cdir / "n.i16", np.int16, "w+", shape=shape[:2])
        for vi, v in enumerate(VIEWS):
            for r, s in enumerate(self.bank.seeds):
                k, d = self.ref_features_compute(v, s)
                kp[vi, r, :len(k)] = k
                desc[vi, r, :len(d)] = d
                cnt[vi, r] = len(k)
            print(f"[index] referencefeatures {v}: {ns} seeds", flush=True)
        for a in (kp, desc, cnt):
            a.flush()
        (cdir / "meta.json").write_text(json.dumps({"n_seeds": ns, "max_kp": self.max_kp_r}), encoding="utf-8")
        size = sum(f.stat().st_size for f in cdir.iterdir())
        return {"bytes": size, "gb": round(size / 2**30, 3)}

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

    def count_inliers(self, pq: np.ndarray, pr: np.ndarray, view: str) -> int:
        if len(pq) < MIN_MATCHES:
            return 0
        H, mask = cv2.findHomography(pq.astype(np.float32), pr.astype(np.float32), cv2.USAC_MAGSAC, 3.0)
        if H is None or mask is None:
            return 0
        inl = pr[mask.ravel().astype(bool)]
        info = self.info[view]
        xi = np.clip(inl[:, 0].round().astype(int), 0, info.shape[1] - 1)
        yi = np.clip(inl[:, 1].round().astype(int), 0, info.shape[0] - 1)
        return int(info[yi, xi].sum())

    def inliers(self, q_rgb: np.ndarray, seeds: list[int]) -> tuple[np.ndarray, list[str | None]]:
        """→ (inliers pr. kandidat (sum over views), view med flest inliers eller None)."""
        q, _ = self._query(q_rgb)
        qf = self._disk(q, self.max_kp_q)[:2] if self.matcher == "lightglue" else None
        counts, best = np.zeros(len(seeds)), []
        for i, s in enumerate(seeds):
            per = {}
            for v in VIEWS:
                if self.matcher == "lightglue":
                    rf = self.ref_features(v, s)
                    pq, pr = self._match_lightglue(qf, rf, q.shape[:2], self.info[v].shape)
                else:
                    pq, pr = self._match_loftr(q, _gray_bg(self.bank.rgba(v, s)))
                per[v] = self.count_inliers(pq, pr, v)
            counts[i] = sum(per.values())
            v_best = max(per, key=per.get)
            best.append(v_best if per[v_best] > 0 else None)
        return counts, best

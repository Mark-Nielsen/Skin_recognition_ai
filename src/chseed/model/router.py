"""Skin-router: genkender hvilket skin (AK-47, Karambit, …) et billede viser.

    chseed-train-router [--iterations N] [--resume artifacts/router/last.pt]

DINOv2-B (CLS ⊕ mean-patch) → Linear(antal skins). Kun de sidste `router.train_blocks` blokke og
hovedet trænes. Et eksperiment viste, at frosne DINOv2-B-features + et lineært lag ramte skinnet
på begge rigtige screenshots, mens den fuldt fintunede samlede model kun ramte det ene: jo mindre
af backbonen, der tilpasses de syntetiske billeder, jo bedre holder den på rigtige billeder.

Data: samme syntetiske generator som specialisterne (alle tilstande), renderet direkte i
routerens opløsning. Validering på det faste syntetiske val-sæt (skaleret ned). Real test logges
kun. Bagefter kalibreres en temperatur (min. NLL på val), så p(skin) er brugbar som sikkerhed.

Skriver artifacts/router/router.pt (vægte, skins, temperatur, val-metrikker) og last.pt.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from chseed.config import Config, load_config
from chseed.data.dataset import MODES
from chseed.io import atomic_torch_save, atomic_write_text

T_GRID = np.exp(np.linspace(np.log(0.05), np.log(10), 120))


class Router(nn.Module):
    def __init__(self, backbone: str, n_items: int, img_size: int, pretrained: bool = True, train_blocks: int = 4):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=img_size)
        d = self.backbone.num_features
        self.n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        self.head = nn.Linear(2 * d, n_items)
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1) * 255)
        n = len(self.backbone.blocks)
        for name, p in self.backbone.named_parameters():
            trainable = name.startswith("norm.") or any(name.startswith(f"blocks.{i}.") for i in range(n - train_blocks, n))
            p.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 B×3×S×S → logits B×n_items."""
        tok = self.backbone.forward_features((x.float() - self.mean) / self.std)
        f = torch.cat([tok[:, 0], tok[:, self.n_prefix:].mean(1)], dim=1)
        return self.head(f.float())


def load_router(path: Path | str, device: torch.device) -> tuple[Router, dict]:
    """→ (router i eval-mode, meta med "items", "temperature", "input_size", …)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    r = Router(m["backbone"], len(m["items"]), m["input_size"], pretrained=False, train_blocks=0)
    r.load_state_dict(ck["model"])
    return r.to(device).eval(), m


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    best, best_nll = 1.0, np.inf
    for T in T_GRID:
        z = logits / T
        z = z - z.max(1, keepdims=True)
        nll = -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()
        if nll < best_nll:
            best, best_nll = float(T), float(nll)
    return best


class RouterEval:
    """Syntetisk val (fast sæt, skaleret til routerens opløsning) + real test (detektor-crop)."""

    def __init__(self, cfg: Config, device: torch.device, use_detector: bool = True):
        from chseed.eval.synthetic_val import build_synthetic_val, read_index
        self.cfg, self.device = cfg, device
        self.items = [it.id for it in cfg.items.items]
        ii = {it: k for k, it in enumerate(self.items)}
        rows = [r for r in read_index(build_synthetic_val(cfg)) if r["item"] in ii]  # kun kendte skins
        self.paths = [r["path"] for r in rows]
        self.y = np.array([ii[r["item"]] for r in rows])
        self.modes = np.array([r["mode"] for r in rows])
        self.item_of_row = np.array([r["item"] for r in rows])
        self.real_x, self.real_y, self.real_meta = self._real(use_detector, ii)

    def _real(self, use_detector: bool, ii: dict):
        from chseed.io import letterbox, load_rgb
        from chseed.retrieval.detect import WeaponDetector, query_crop
        rt = self.cfg.resolve(self.cfg.data.real_test_dir)
        lab = rt / "labels.csv"
        if not lab.exists():
            return None, None, []
        with open(lab, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("item") or "ak-47") in ii]
        det = WeaponDetector(self.cfg.detector, str(self.device)) if use_detector and self.cfg.detector.enabled else None
        xs, ys, meta = [], [], []
        for r in rows:
            crop, info = query_crop(load_rgb(rt / "images" / r["filename"]), det)
            xs.append(letterbox(crop, self.cfg.router.input_size))
            ys.append(ii[r.get("item") or "ak-47"])
            meta.append({"filename": r["filename"], "item": r.get("item") or "ak-47", "crop_source": info["source"]})
        del det
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return (np.stack(xs) if xs else None), np.array(ys), meta

    @torch.no_grad()
    def logits(self, model: Router, x_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(x_np).permute(0, 3, 1, 2).to(self.device)
        s = self.cfg.router.input_size
        if x.shape[-1] != s:
            x = F.interpolate(x.float(), size=(s, s), mode="bilinear", antialias=True, align_corners=False)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return model(x).float().cpu().numpy()

    def run(self, model: Router) -> dict:
        from chseed.eval.synthetic_val import load_images
        model.eval()
        lg = np.concatenate([self.logits(model, load_images(self.paths[i:i + 128]))
                             for i in range(0, len(self.paths), 128)])
        ok = lg.argmax(1) == self.y
        res = {"synthetic": {"all": float(ok.mean()), **{m: float(ok[self.modes == m].mean()) for m in MODES}},
               "synthetic_by_item": {it: float(ok[self.item_of_row == it].mean()) for it in self.items},
               "_logits": lg}
        if self.real_x is not None:
            rl = self.logits(model, self.real_x)
            p = torch.softmax(torch.from_numpy(rl), 1).numpy()
            res["real"] = {"acc": float((rl.argmax(1) == self.real_y).mean()), "n": len(self.real_y)}
            res["real_detail"] = [{**m, "predicted": self.items[int(p[i].argmax())],
                                   "p_true": round(float(p[i, self.real_y[i]]), 4)}
                                  for i, m in enumerate(self.real_meta)]
        return res


def lr_factor(it: int, total: int, warmup: int) -> float:
    if it < warmup:
        return (it + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (it - warmup) / max(1, total - warmup))))


def main() -> None:
    ap = argparse.ArgumentParser(description="Træn skin-routeren")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--profile", default="low", help="profilen bestemmer val-sættets opløsning (low = 336)")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    from torch.utils.data import DataLoader

    from chseed.data.dataset import PKBatches, catalog_classes
    from chseed.model.embedder import pick_device

    cfg = load_config(args.config, args.profile)
    rc = cfg.router
    if args.iterations:
        rc.iterations = args.iterations
    torch.manual_seed(rc.seed)
    device = pick_device()
    items = [it.id for it in cfg.items.items]
    classes = catalog_classes(cfg)
    item_of = torch.tensor([items.index(i) for i, _ in classes])
    out = cfg.router_dir
    out.mkdir(parents=True, exist_ok=True)

    model = Router(rc.backbone, len(items), rc.input_size, pretrained=True, train_blocks=rc.train_blocks).to(device)
    head_p = list(model.head.parameters())
    bb_p = [p for p in model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": bb_p, "base_lr": rc.lr_backbone, "weight_decay": rc.weight_decay},
                             {"params": head_p, "base_lr": rc.lr_head, "weight_decay": 1e-4}])
    start, best = 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["iteration"], ck.get("best", -1.0)

    # Generatoren renderer direkte i routerens opløsning (hurtigere end 336 + nedskalering)
    gcfg = cfg.model_copy(deep=True)
    gcfg.model.input_size = rc.input_size
    ds = PKBatches(gcfg, classes, rc.batch, 1, base_seed=rc.seed * 1_000_003 + start)
    loader = DataLoader(ds, batch_size=None, num_workers=rc.num_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=2 if rc.num_workers else None, persistent_workers=rc.num_workers > 0)
    ev = RouterEval(cfg, device)
    n_train = sum(p.numel() for p in bb_p + head_p)
    print(f"[router] {device} | {len(items)} skins | {rc.backbone} @ {rc.input_size} | {n_train / 1e6:.1f} M "
          f"trænbare parametre | batch {rc.batch} | iterationer {start}→{rc.iterations}", flush=True)
    log = open(out / "train_log.csv", "a", newline="", encoding="utf-8")
    meta_base = {"backbone": rc.backbone, "input_size": rc.input_size, "items": items,
                 "detector_prompt": cfg.detector.prompt}

    def save(path: Path, it: int, extra: dict | None = None, with_opt: bool = True) -> None:
        ck = {"model": model.state_dict(), "iteration": it, "best": best, "meta": {**meta_base, **(extra or {})}}
        if with_opt:
            ck["opt"] = opt.state_dict()
        atomic_torch_save(ck, path)

    model.train()
    it_data = iter(loader)
    t_last, wait, losses, accs, n_seen = time.perf_counter(), 0.0, [], [], 0
    for it in range(start, rc.iterations):
        f = lr_factor(it, rc.iterations, rc.warmup)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        t0 = time.perf_counter()
        x, yc = next(it_data)
        wait += time.perf_counter() - t0
        y = item_of[yc].to(device, non_blocking=True)
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y, label_smoothing=rc.label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bb_p + head_p, 1.0)
        opt.step()
        losses.append(loss.item())
        accs.append((logits.argmax(1) == y).float().mean().item())
        n_seen += len(y)
        done = it + 1
        if done % 50 == 0:
            dt = time.perf_counter() - t_last
            print(f"[router] it {done} loss {np.mean(losses):.3f} acc {np.mean(accs):.3f} "
                  f"{n_seen / dt:.0f} samples/s data-vent {wait / dt:.0%}", flush=True)
            csv.writer(log).writerow([done, np.mean(losses), np.mean(accs), n_seen / dt])
            log.flush()
            t_last, wait, losses, accs, n_seen = time.perf_counter(), 0.0, [], [], 0
        if done % rc.val_every == 0 or done == rc.iterations:
            res = ev.run(model)
            model.train()
            s = res["synthetic"]
            real = res.get("real", {})
            print(f"[router-val] it {done} syntetisk {s['all']:.3f} | " +
                  " ".join(f"{m} {s[m]:.3f}" for m in MODES) +
                  f" | real {real.get('acc', float('nan')):.2f} " +
                  str([(d['filename'], d['predicted'], d['p_true']) for d in res.get('real_detail', [])]), flush=True)
            save(out / "last.pt", done)
            if s["all"] > best:
                best = s["all"]
                T = fit_temperature(res["_logits"], ev.y)
                metrics = {k: v for k, v in res.items() if not k.startswith("_")}
                save(out / "router.pt", done, {"temperature": T, "iteration": done, "val": metrics}, with_opt=False)
                atomic_write_text(out / "meta.json", json.dumps({**meta_base, "temperature": T, "iteration": done,
                                                                 "val": metrics}, indent=1))
                print(f"[router-val] ny router.pt (syntetisk {best:.3f}, T={T:.3f})", flush=True)
    log.close()
    print(f"[router] færdig. Bedste syntetiske nøjagtighed {best:.3f}. {out / 'router.pt'}")


if __name__ == "__main__":
    main()

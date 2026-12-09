"""Fase 3b – træning af en specialist: DINOv2 + sub-center ArcFace for ét skin.

    chseed-train --profile low --item nomad-knife [--init ckpt | --no-init] [--resume ckpt]
    chseed-train --item ak-47 --import-ckpt artifacts/ckpt/best_ak47.pt   # brug en færdig model

En specialist kender kun ét skins seeds (én klasse pr. seed). Routeren (chseed-train-router)
afgør, hvilken specialist et billede sendes til. Iterationsbaseret: hvert step er en frisk
PK-batch fra generatoren. Validering hvert `val_every` step på skinnets del af det faste syntetiske
val-sæt; best.pt vælges på syntetisk top-3 over alle tilstande. Real test logges, men bruges ALDRIG
til valg. Den bedste model gemmes (uden optimizer-tilstand) i artifacts/specialists/<skin>/best.pt.

--init (standard: specialist.init i config, den samlede 22-skins-model): backbone/projektion
kopieres; klassevægte for klasser, checkpointet kender, kopieres, og alle andre initialiseres ved
"imprinting": gennemsnittet af embeddings af 2 syntetiske samples pr. klasse.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from chseed.config import Config, config_from_dict, load_config
from chseed.data.dataset import PKBatches, catalog_classes
from chseed.io import atomic_torch_save
from chseed.model.embedder import Embedder, pick_device
from chseed.model.losses import SubCenterArcFace


def build_model(cfg: Config, n_classes: int, pretrained: bool = True) -> tuple[Embedder, SubCenterArcFace]:
    m = Embedder(cfg.model.backbone, cfg.model.embed_dim, cfg.model.input_size, pretrained, cfg.model.freeze_blocks)
    h = SubCenterArcFace(cfg.model.embed_dim, n_classes, cfg.loss.subcenters, cfg.loss.s, cfg.loss.m)
    return m, h


def ckpt_classes(ck: dict) -> list[tuple[str, int]]:
    """Klasserne i et checkpoint. Ældre AK-47-checkpoints har kun en seed-liste."""
    if "classes" in ck:
        return [(str(i), int(s)) for i, s in ck["classes"]]
    return [("ak-47", int(s)) for s in ck["seeds"]]


def load_model(ckpt_path: Path | str, device: torch.device):
    """→ (embedder, head, cfg, classes). Bruger config'en, der er gemt i checkpointet."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ck["config"])
    if cfg.catalog is None:  # gammelt AK-47-checkpoint: hent kataloget fra den nuværende config
        cfg = cfg.model_copy(update={"catalog": load_config("configs/default.yaml").catalog})
    classes = ckpt_classes(ck)
    model, head = build_model(cfg, len(classes), pretrained=False)
    model.load_state_dict(ck["model"])
    head.load_state_dict(ck["head"])
    return model.to(device).eval(), head.to(device).eval(), cfg, classes


@torch.no_grad()
def warm_start(model: Embedder, head: SubCenterArcFace, cfg: Config, classes: list, init: Path | str,
               device: torch.device) -> dict:
    """Kopiér backbone + kendte klassevægte fra `init`; imprint resten (se modul-docstring)."""
    from chseed.eval.synthetic_val import build_imprint_set, load_images, read_index

    ck = torch.load(init, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    old = {c: i for i, c in enumerate(ckpt_classes(ck))}
    k = head.k
    W_old = ck["head"]["weight"].view(-1, k, head.weight.shape[1])
    W = head.weight.data.view(-1, k, head.weight.shape[1])
    copied = [j for j, c in enumerate(classes) if c in old]
    for j in copied:
        W[j] = W_old[old[classes[j]]].to(W)
    idx = {c: j for j, c in enumerate(classes)}
    todo = set(range(len(classes))) - set(copied)
    rows = []
    if todo:  # kun hvis init-modellen ikke kender alle klasser
        need = sorted({classes[j][0] for j in todo})
        rows = [r for r in read_index(build_imprint_set(cfg, items=need))
                if (r["item"], r["seed"]) in idx and idx[(r["item"], r["seed"])] in todo]
    model.to(device).eval()
    sums = torch.zeros(len(classes), W.shape[2], device=device)
    amp = device.type == "cuda"
    for i in range(0, len(rows), 128):
        b = rows[i:i + 128]
        x = torch.from_numpy(load_images([r["path"] for r in b])).permute(0, 3, 1, 2).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            e = model(x).float()
        sums.index_add_(0, torch.tensor([idx[(r["item"], r["seed"])] for r in b], device=device), e)
    proto = torch.nn.functional.normalize(sums, dim=1).cpu()
    g = torch.Generator().manual_seed(0)
    for j in todo:
        W[j] = proto[j][None] + 0.02 * torch.randn(k, W.shape[2], generator=g)
    model.train()
    return {"init": str(init), "copied": len(copied), "imprinted": len(todo)}


def param_groups(model: Embedder, head: SubCenterArcFace, cfg: Config) -> list[dict]:
    """Layer-wise LR-decay for backbone; ingen weight decay på bias/norm/1-D-parametre."""
    t = cfg.train
    blocks = model.backbone.blocks
    n = len(blocks)
    groups: dict[tuple, dict] = {}

    def add(p, lr, name):
        if not p.requires_grad:
            return
        wd = 0.0 if p.ndim <= 1 or name.endswith(".bias") else t.weight_decay
        key = (lr, wd)
        groups.setdefault(key, {"params": [], "lr": lr, "base_lr": lr, "weight_decay": wd})["params"].append(p)

    for i, b in enumerate(blocks):
        for name, p in b.named_parameters():
            add(p, t.lr_backbone * t.layer_decay ** (n - i), name)
    block_ids = {id(p) for p in blocks.parameters()}
    for name, p in model.backbone.named_parameters():
        if id(p) not in block_ids:
            add(p, t.lr_backbone, name)
    for name, p in list(model.proj.named_parameters()) + list(model.bn.named_parameters()):
        add(p, t.lr_head, name)
    for name, p in head.named_parameters():
        add(p, t.lr_head, name)
    return list(groups.values())


def lr_factor(it: int, total: int, warmup: int) -> float:
    if it < warmup:
        return (it + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (it - warmup) / max(1, total - warmup))))


def export_specialist(ck: dict, dst: Path, item: str, cfg_dump: dict, source: str) -> None:
    """Gem en specialist uden optimizer-tilstand (kun det, inferens og evaluering skal bruge)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save({"model": ck["model"], "head": ck["head"], "config": cfg_dump, "classes": ck_classes_list(ck),
                       "item": item, "iteration": ck.get("iteration"), "source": source}, dst)


def ck_classes_list(ck: dict) -> list[list]:
    return [list(c) for c in ckpt_classes(ck)]


def import_specialist(cfg: Config, item: str, src: Path) -> Path:
    """Gør et eksisterende checkpoint (fx den oprindelige AK-47-model) til specialist for `item`.
    Model- og loss-opsætningen tages fra checkpointet; resten (katalog, detektor …) fra config."""
    ck = torch.load(src, map_location="cpu", weights_only=False)
    classes = ckpt_classes(ck)
    if {i for i, _ in classes} != {item}:
        raise SystemExit(f"{src} indeholder andre skins end {item} – træn en specialist i stedet")
    old = ck["config"]
    dump = cfg.model_dump(mode="json")
    dump.update({"model": old["model"], "loss": old["loss"], "train": old["train"]})
    dst = cfg.specialist_dir(item) / "best.pt"
    export_specialist(ck, dst, item, dump, source=str(src))
    return dst


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "ukendt"


def main() -> None:
    ap = argparse.ArgumentParser(description="Fase 3b: træn en specialist for ét skin")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--item", required=True, help="skin-id fra configs/items.yaml")
    ap.add_argument("--import-ckpt", default=None, help="brug et færdigt checkpoint som specialist (ingen træning)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None, help="warm start fra checkpoint (standard: specialist.init i config)")
    ap.add_argument("--no-init", action="store_true", help="start fra DINOv2 uden warm start")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--no-first-person", action="store_true", help="ablation: træn uden first_person-tilstand")
    ap.add_argument("--name", default="")
    ap.add_argument("--stop-at", type=int, default=None,
                    help="stop (med validering) efter N iterationer, men behold LR-schedulen for --iterations")
    args = ap.parse_args()

    from chseed.eval.evaluate import Evaluator  # undgå cirkulær import

    cfg = load_config(args.config, args.profile)
    cfg.items.item(args.item)  # KeyError ved ukendt skin
    if args.import_ckpt:
        print(f"[train] specialist for {args.item}: {import_specialist(cfg, args.item, Path(args.import_ckpt))}")
        return
    if args.iterations:
        cfg.train.iterations = args.iterations
    t = cfg.train
    torch.manual_seed(t.seed)
    np.random.seed(t.seed)
    device = pick_device()
    if device.type == "cpu":
        print("[train] ADVARSEL: ingen GPU fundet – brug --profile low")
    classes = [c for c in catalog_classes(cfg) if c[0] == args.item]
    init = None if args.no_init else (args.init or (cfg.resolve(cfg.specialist.init) if cfg.specialist.init else None))
    mode_probs = {"first_person": 0.0} if args.no_first_person else None

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{args.item}" + (f"_{args.name}" if args.name else "")
    run = cfg.artifacts / "runs" / stamp
    run.mkdir(parents=True, exist_ok=True)
    cfg_dump = cfg.model_dump(mode="json")
    (run / "config.yaml").write_text(yaml.safe_dump(cfg_dump, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (run / "git_hash.txt").write_text(git_hash() + "\n", encoding="utf-8")

    model, head = build_model(cfg, len(classes))
    if init and not args.resume:
        info = warm_start(model, head, cfg, classes, init, device)
        (run / "init.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(f"[train] warm start: {info}", flush=True)
    model.to(device)
    head.to(device)
    opt = torch.optim.AdamW(param_groups(model, head, cfg), betas=(0.9, 0.999))
    start, best = 0, -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["iteration"], ck.get("best", -1.0)
        print(f"[train] genoptager fra iteration {start}")

    nw = t.num_workers if t.num_workers >= 0 else max(1, (os.cpu_count() or 2) - 1)
    ds = PKBatches(cfg, classes, t.P, t.K, base_seed=t.seed * 1_000_003 + start, mode_probs=mode_probs)
    loader = DataLoader(ds, batch_size=None, num_workers=nw, pin_memory=device.type == "cuda",
                        prefetch_factor=2 if nw else None, persistent_workers=nw > 0)
    evaluator = Evaluator(cfg, device, classes=classes)
    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(str(run / "tb"))
    log_f = open(run / "train_log.csv", "a", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["iteration", "loss", "acc", "lr_head", "samples_per_s", "data_wait_frac"])
    val_f = open(run / "val_log.jsonl", "a", encoding="utf-8")
    spec_ckpt = cfg.specialist_dir(args.item) / "best.pt"
    amp = t.amp and device.type == "cuda"

    def save(path: Path, it: int) -> None:
        atomic_torch_save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                           "iteration": it, "best": best, "config": cfg_dump,
                           "classes": [list(c) for c in classes],
                           "git": git_hash()}, path)

    print(f"[train] {device} | specialist {args.item} | {len(classes)} klasser | profil={cfg.profile} | input={cfg.model.input_size} | P×K={t.P}×{t.K} "
          f"accum={t.accum} | workers={nw} | iterationer {start}→{t.iterations} | run {run}", flush=True)
    model.train()
    head.train()
    it_data = iter(loader)
    t_last, wait, n_seen, losses, accs = time.perf_counter(), 0.0, 0, [], []
    for it in range(start, t.iterations):
        f = lr_factor(it, t.iterations, t.warmup)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        opt.zero_grad(set_to_none=True)
        for _ in range(t.accum):
            t0 = time.perf_counter()
            x, y = next(it_data)
            wait += time.perf_counter() - t0
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                emb = model(x)
            loss, cos = head(emb, y)
            (loss / t.accum).backward()
            losses.append(loss.item())
            accs.append((cos.argmax(1) == y).float().mean().item())
            n_seen += len(y)
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], t.grad_clip)
        opt.step()
        done = it + 1
        if done % t.log_every == 0:
            dt = time.perf_counter() - t_last
            row = [done, np.mean(losses), np.mean(accs), opt.param_groups[-1]["lr"], n_seen / dt, wait / dt]
            log.writerow(row)
            log_f.flush()
            for k, v in zip(["loss", "acc", "lr_head", "samples_per_s", "data_wait_frac"], row[1:]):
                tb.add_scalar(f"train/{k}", v, done)
            print(f"[train] it {done} loss {row[1]:.3f} acc {row[2]:.3f} lr {row[3]:.2e} "
                  f"{row[4]:.0f} samples/s data-vent {row[5]:.0%}", flush=True)
            t_last, wait, n_seen, losses, accs = time.perf_counter(), 0.0, 0, [], []
        if done % t.ckpt_every == 0 or done == t.iterations:
            save(run / "last.pt", done)
        last = done == t.iterations or done == args.stop_at
        if done % t.val_every == 0 or last:
            model.eval()
            head.eval()
            res = evaluator.evaluate_finetuned(model, head, sets=("synthetic", "real"), tta=cfg.retrieval.tta_flip)
            model.train()
            head.train()
            score = res["synthetic"]["all"]["top3"]
            res["iteration"] = done
            val_f.write(json.dumps(res) + "\n")
            val_f.flush()
            for s, d in res.items():
                if isinstance(d, dict):
                    for g, mtr in d.items():
                        for k, v in mtr.items():
                            if k != "n" and isinstance(v, float):
                                tb.add_scalar(f"val_{s}/{g}/{k}", v, done)
            sa = res["synthetic"]
            print(f"[val] it {done} syntetisk top3 {score:.3f} top1 {sa['all']['top1']:.3f} | " +
                  " ".join(f"{m} {sa[m]['top3']:.3f}" for m in ("first_person", "inspect", "part_crop") if m in sa) +
                  f" | real top3 {res.get('real', {}).get('all', {}).get('top3', float('nan')):.2f}", flush=True)
            if score > best:
                best = score
                save(run / "best.pt", done)
                if not args.no_first_person and not args.stop_at:  # ablationer overskriver ikke den rigtige model
                    export_specialist({"model": model.state_dict(), "head": head.state_dict(), "iteration": done,
                                       "classes": [list(c) for c in classes]}, spec_ckpt, args.item, cfg_dump,
                                      source=str(run / "best.pt"))
                print(f"[val] ny best.pt (top3 {best:.3f})", flush=True)
        if args.stop_at and done >= args.stop_at:
            break
    save(run / "last.pt", done)
    log_f.close()
    val_f.close()
    tb.close()
    print(f"[train] færdig. best top3 {best:.3f}. Run: {run}. Specialist: {spec_ckpt}")


if __name__ == "__main__":
    main()

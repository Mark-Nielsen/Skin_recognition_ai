"""Fase 5 – ablationer, detektor-hit-rate og fejlanalyse → artifacts/eval/summary.md (alle skins).

    chseed-eval --ablations [--ckpt artifacts/ckpt/best.pt] [--n-screens 150] [--rerank-n 30]

Ablationer:
  zero-shot vs fine-tuned          (hele syntetisk val + real; baseline.json fra Fase 3a)
  med/uden flip-TTA                (hele syntetisk val + real)
  med/uden auto-crop               (real + syntetiske first-person-skærme)
  med/uden re-ranking, LightGlue vs LoFTR (delsæt af syntetisk val i høj opløsning + real)
  med/uden first_person i træning  (runs sammenlignet ved samme iteration)
Fejlanalyse: real-test-fejl (rang > 3) gemmes som query-crop + top-3 + korrekt seed.
Re-ranking sker inden for det rigtige skin (som ved inferens, når skinnet er genkendt).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from chseed.config import Config
from chseed.data.dataset import MODES, SyntheticGenerator
from chseed.eval.metrics import summarize
from chseed.eval.synthetic_val import VAL_RNG, load_images
from chseed.io import letterbox, load_rgb
from chseed.retrieval.predict import combine

SCREEN_RNG = 4242
BETA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def fmt(m: dict | None) -> str:
    if not m or not m.get("n"):
        return "–"
    skin = f"skin {m['item_acc']:.3f} · " if "item_acc" in m else ""
    return f"{skin}{m['top1']:.3f} / **{m['top3']:.3f}** / {m['top10']:.3f} / {m['mrr']:.3f}"


def run_ablations(cfg: Config, ckpt: Path, n_screens: int = 150, rerank_n: int = 30) -> Path:
    from chseed.eval.evaluate import Evaluator
    from chseed.model.embedder import pick_device
    from chseed.model.train import load_model
    from chseed.retrieval.detect import WeaponDetector, query_crop

    device = pick_device()
    model, head, mcfg, classes = load_model(ckpt, device)
    idx = {c: i for i, c in enumerate(classes)}
    out = cfg.artifacts / "eval"
    out.mkdir(parents=True, exist_ok=True)
    score_fn = lambda x: head.cosine(model(x)) * head.s  # noqa: E731
    rows: list[tuple[str, str, str, str]] = []  # (ablation, variant, syntetisk, real)
    notes: list[str] = []
    t_all = time.perf_counter()

    # ---------------------------------------------------- zero-shot vs fine-tuned, TTA
    ev = Evaluator(mcfg, device, use_detector=True, classes=classes)
    ft = ev.evaluate_finetuned(model, head, tta=True)
    ft_notta = ev.evaluate_finetuned(model, head, tta=False)
    (out / "finetuned.json").write_text(json.dumps(ft, indent=2), encoding="utf-8")
    base_p = out / "baseline.json"
    base = json.loads(base_p.read_text(encoding="utf-8")) if base_p.exists() else None
    if base:
        rows.append(("Model", "Zero-shot DINOv2 (frossen, galleri 2/klasse)", fmt(base["synthetic"]["all"]), fmt(base["real"]["all"])))
    rows.append(("Model", "Fine-tuned (sub-center ArcFace)", fmt(ft["synthetic"]["all"]), fmt(ft["real"]["all"])))
    rows.append(("Flip-TTA", "med", fmt(ft["synthetic"]["all"]), fmt(ft["real"]["all"])))
    rows.append(("Flip-TTA", "uden", fmt(ft_notta["synthetic"]["all"]), fmt(ft_notta["real"]["all"])))

    # ------------------------------------------------------------------- auto-crop
    ev_nodet = Evaluator(mcfg, device, use_detector=False, classes=classes)
    ft_nodet = ev_nodet.evaluate_finetuned(model, head, sets=("real",), tta=True)
    det = WeaponDetector(cfg.detector, str(device))
    gen = SyntheticGenerator(mcfg, hard=True)
    rng_s = np.random.default_rng(SCREEN_RNG)
    hits, ious, crop_imgs, full_imgs, ys = 0, [], [], [], []
    t0 = time.perf_counter()
    for i in range(n_screens):
        item, seed = classes[int(rng_s.integers(len(classes)))]
        screen, meta = gen.first_person(item, seed, np.random.default_rng([SCREEN_RNG, i]), full_screen=True)
        box, _ = det.detect(screen)
        j = iou(box, meta["gt_box"]) if box else 0.0
        ious.append(j)
        hits += j >= 0.5
        crop, _ = query_crop(screen, det)
        crop_imgs.append(letterbox(crop, mcfg.model.input_size))
        full_imgs.append(letterbox(screen, mcfg.model.input_size))
        ys.append(idx[(item, seed)])
    det_time = (time.perf_counter() - t0) / n_screens
    ys = np.array(ys)

    def stream_ranks(imgs):
        return ev.score_stream(score_fn, (imgs[i:i + 64] for i in range(0, len(imgs), 64)), ys, True)["rank"]

    r_crop = stream_ranks(np.stack(crop_imgs))
    r_full = stream_ranks(np.stack(full_imgs))
    rows.append(("Auto-crop (detektor)", f"med ({n_screens} syntetiske FP-skærme / real)", fmt(summarize(r_crop)),
                 fmt(ft["real"]["all"])))
    rows.append(("Auto-crop (detektor)", "uden (hele skærmen)", fmt(summarize(r_full)), fmt(ft_nodet["real"]["all"])))
    real_hits = sum(d["crop_source"] == "detector" for d in ft["real_detail"])
    det_report = {"synthetic_screens": n_screens, "hit_rate_iou50": hits / n_screens,
                  "mean_iou": float(np.mean(ious)), "real_hits": f"{real_hits}/{len(ft['real_detail'])}",
                  "sec_per_image_incl_crop": det_time}
    del det

    # ------------------------------------------------------------------ re-ranking
    from chseed.retrieval.rerank import Reranker
    paths, y, modes, _ = ev.synthetic()
    k = cfg.retrieval.k
    item_of = ev.item_of.cpu().numpy()
    ii = {it: j for j, it in enumerate(ev.item_ids)}
    rng = np.random.default_rng(1)
    sub = sorted(int(i) for m in MODES for i in rng.choice([j for j, mm in enumerate(modes) if mm == m],
                                                             rerank_n, replace=False))

    def in_item_candidates(imgs, labels):
        """Top-K logits inden for det rigtige skin + den rigtiges position."""
        lg = ev._batch_scores(score_fn, imgs, True).cpu().numpy()
        cand = np.stack([np.nonzero(item_of == item_of[t])[0][np.argsort(-lg[j, item_of == item_of[t]])[:k]]
                         for j, t in enumerate(labels)])
        lk = np.take_along_axis(lg, cand, 1)
        pos = np.array([int(np.nonzero(c == t)[0][0]) if t in c else -1 for c, t in zip(cand, labels)])
        return cand, lk, pos

    ysub = y[sub]
    cand, lk, pos = in_item_candidates(load_images([paths[i] for i in sub]), ysub)
    gen_raw = SyntheticGenerator(mcfg, hard=True)
    gen_raw.raw = True
    queries = []
    for i in sub:
        mi = MODES.index(modes[i])
        rep = int(paths[i].stem.rsplit("_", 1)[1])
        item, s = classes[y[i]]
        queries.append(gen_raw.sample(item, s, np.random.default_rng([VAL_RNG, ii[item], s, mi + 1, rep]), MODES[mi])[0])
    # real: kandidater + crops
    rimgs, ry, rmeta = ev.real()
    rcand, rlk, rpos = in_item_candidates(rimgs, ry)
    rt = cfg.resolve(cfg.data.real_test_dir)
    rcrops = []
    for m in rmeta:
        x, yy, w, h = m["box"]
        rcrops.append(load_rgb(rt / "images" / m["filename"])[yy:yy + h, x:x + w])

    def pos_ranks(final, p):
        order = np.argsort(-final, 1)
        return np.array([int(np.nonzero(o == q)[0][0]) if q >= 0 else 10**6 for o, q in zip(order, p)])

    rr_detail = {}
    for matcher in ("lightglue", "loftr"):
        rr = Reranker(cfg, cfg.artifacts / "index", device, matcher=matcher)
        t0 = time.perf_counter()
        inl = np.stack([rr.inliers(q, classes[cand[j][0]][0], [classes[c][1] for c in cand[j]])[0]
                        for j, q in enumerate(queries)])
        sec = (time.perf_counter() - t0) / len(queries)
        rinl = np.stack([rr.inliers(q, classes[rcand[j][0]][0], [classes[c][1] for c in rcand[j]])[0]
                         for j, q in enumerate(rcrops)])
        best_b = max(BETA_GRID, key=lambda b: ((pos_ranks(combine(lk, inl, b), pos) < 3).mean(), -b))
        rs = pos_ranks(combine(lk, inl, best_b), pos)
        rr_real = pos_ranks(combine(rlk, rinl, best_b), rpos)
        if matcher == "lightglue":
            rows.append(("Re-ranking", f"uden (delsæt {len(sub)} syntetiske)",
                         fmt(summarize(pos_ranks(combine(lk, None, 0), pos))),
                         fmt(summarize(pos_ranks(combine(rlk, None, 0), rpos)))))
        rows.append(("Re-ranking", f"{matcher} (β={best_b}, {sec:.1f} s/query)", fmt(summarize(rs)), fmt(summarize(rr_real))))
        true_inl = [inl[j, p] for j, p in enumerate(pos) if p >= 0]
        other_inl = [np.delete(inl[j], p).mean() for j, p in enumerate(pos) if p >= 0]
        rtrue = [int(rinl[j, p]) for j, p in enumerate(rpos) if p >= 0]
        rother = [float(np.delete(rinl[j], p).mean()) for j, p in enumerate(rpos) if p >= 0]
        rr_detail[matcher] = {"beta": best_b, "sec_per_query": sec,
                              "syn_inliers_true_mean": float(np.mean(true_inl)),
                              "syn_inliers_other_mean": float(np.mean(other_inl)),
                              "real_inliers_true": rtrue, "real_inliers_other_mean": rother}
        del rr

    # ------------------------------------------------------ first_person i træning
    runs = sorted((cfg.artifacts / "runs").glob("*"))
    main_run = next((r for r in reversed(runs) if r.name.endswith("_multi")), None)
    nofp_run = next((r for r in reversed(runs) if r.name.endswith("_noFP")), None)
    if main_run and nofp_run and (nofp_run / "val_log.jsonl").exists():
        vn = [json.loads(line) for line in open(nofp_run / "val_log.jsonl", encoding="utf-8")]
        if vn:
            it = vn[-1]["iteration"]
            vm = {json.loads(line)["iteration"]: json.loads(line) for line in open(main_run / "val_log.jsonl", encoding="utf-8")}
            if it in vm:
                for name, v in (("med first_person", vm[it]), ("uden first_person", vn[-1])):
                    rows.append((f"Træningsdata (it {it})", name,
                                 f"FP: {fmt(v['synthetic']['first_person'])} · alle: {v['synthetic']['all']['top3']:.3f}",
                                 fmt(v["real"]["all"])))

    # -------------------------------------------------------------- fejlanalyse
    fail_dir = out / "failures"
    fail_dir.mkdir(exist_ok=True)
    n_fail = 0
    for d, crop in zip(ft["real_detail"], rcrops):
        if d["rank"] <= 3:
            continue
        n_fail += 1
        save_failure(cfg, fail_dir / f"{Path(d['filename']).stem}.png", crop, (d["item"], d["seed"]),
                     [tuple(c) for c in d["top3"]])

    # ------------------------------------------------------------------ rapport
    L = ["# Fase 5 – evaluering og ablationer", "",
         f"Checkpoint: `{ckpt}` · input {mcfg.model.input_size} px · profil `{mcfg.profile}`.", "",
         "Metrikker: skin-nøjagtighed · top-1 / **top-3** / top-10 / MRR over alle (skin, seed)-klasser. "
         "Syntetisk = det faste val-sæt (hver 4. seed × 3 tilstande × 22 skins, hårde parametre) medmindre "
         "andet er angivet. Real = `data/real_test` (kun rapportering).", "",
         "| Ablation | Variant | Syntetisk | Real |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    L += ["", "## Fine-tuned pr. tilstand (syntetisk val, med TTA)", "",
          "| Tilstand | top-1 / top-3 / top-10 / MRR |", "|---|---|"]
    L += [f"| {g} | {fmt(m)} |" for g, m in ft["synthetic"].items()]
    L += ["", "## Fine-tuned pr. skin (syntetisk val, med TTA)", "",
          "| Skin | skin-nøjagtighed · top-1 / top-3 / top-10 / MRR | top-3 givet skin |", "|---|---|---|"]
    L += [f"| {g} | {fmt(m)} | {m['top3_given_item']:.3f} |" for g, m in ft["synthetic_by_item"].items()]
    L += ["", "## Real test", "", "| Fil | Skin | Seed | Rang | Top-3 | Crop |", "|---|---|---|---|---|---|"]
    L += [f"| {d['filename']} | {d['item']} | {d['seed']} | {d['rank']} | {d['top3']} | {d['crop_source']} |"
          for d in ft["real_detail"]]
    L += ["", f"## Detektor (Grounding DINO tiny, \"{cfg.detector.prompt}\")", "",
          f"- Syntetiske first-person-skærme: hit-rate (IoU ≥ 0,5) **{det_report['hit_rate_iou50']:.1%}**, "
          f"gns. IoU {det_report['mean_iou']:.2f} ({n_screens} skærme).",
          f"- Real test: detektion i {det_report['real_hits']} billeder.",
          "", "## Re-ranking (inliers i informationsmasken)", ""]
    for mname, d in rr_detail.items():
        L.append(f"- {mname}: syntetisk gns. inliers korrekt seed {d['syn_inliers_true_mean']:.1f} vs. andre "
                 f"{d['syn_inliers_other_mean']:.1f}; real: korrekt seed {d['real_inliers_true']} vs. andre "
                 f"{[round(x, 1) for x in d['real_inliers_other_mean']]}; {d['sec_per_query']:.1f} s/query.")
    L += ["", f"Fejlanalyse: {n_fail} real-test-fejl (rang > 3) gemt i `artifacts/eval/failures/`.", ""]
    L += notes
    L.append(f"\nKøretid for ablationerne: {(time.perf_counter() - t_all) / 60:.1f} min.")
    p = out / "summary.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "ablations.json").write_text(json.dumps({"rows": rows, "detector": det_report, "rerank": rr_detail},
                                                   indent=2, default=float), encoding="utf-8")
    return p


def save_failure(cfg: Config, path: Path, crop: np.ndarray, true_cls: tuple[str, int],
                 top3: list[tuple[str, int]]) -> None:
    """Query-crop | top-3 Back-referencer | korrekt klasse – side om side."""
    from chseed.data.refs import RefBank, refs_dir
    banks: dict[str, RefBank] = {}
    H = 220

    def tile(rgb, label):
        im = cv2.resize(rgb, (max(1, int(rgb.shape[1] * H / rgb.shape[0])), H))
        im = np.ascontiguousarray(im)
        cv2.putText(im, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        return im

    def ref(cls):
        item, seed = cls
        b = banks.setdefault(item, RefBank(refs_dir(cfg.artifacts, item)))
        a = b.rgba("back", seed).astype(np.float32)
        return (a[..., :3] * a[..., 3:] / 255 + 255 * (1 - a[..., 3:] / 255)).astype(np.uint8)

    tiles = [tile(crop, "query")] + [tile(ref(c), f"#{i + 1} {c[0]} {c[1]}") for i, c in enumerate(top3)]
    tiles.append(tile(ref(true_cls), f"korrekt {true_cls[0]} {true_cls[1]}"))
    cv2.imwrite(str(path), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))

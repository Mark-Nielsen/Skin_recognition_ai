Made with Claude Code. It started as one big model meant to recognise every skin pattern, but it didn't work as intended. So it was changed into a model that recognises the skin type and reroutes the image to a specialist for that specific skin. For example, if an image of a Nomad Knife comes in, it first works out that it is a Nomad, and the image is then sent on to the Nomad specialist.

AI explanation of the product:
# chseed – Case Hardened Pattern Finder (CS2)

Upload a CS2 screenshot (`.jpg`/`.png`) of **any Case Hardened skin**. A **router** recognises
which of the 22 skins it is (AK-47, Five-SeveN, MAC-10, Hydra Gloves and 18 knives) and passes the
image on to a **specialist**: a model trained only on that skin's seeds. The specialist answers
with the **3 most likely pattern seeds**, their relative confidence and reference images, so you
can compare for yourself. If you already know the skin, you can pick its specialist directly and
skip the router. The original specification (AK-47 only) is in [SPEC.md](SPEC.md).

```
upload ─┬─ Model: Auto ──→ crop (Grounding DINO "a weapon.") → router (DINOv2-B, 22 skins) ─┐
        └─ Model: <skin> specialist ──────────────────────────────────────────────────────┤
                                                                                           ▼
        crop with the skin's own prompt ("a rifle.", "a knife.", "a glove." …; adjustable in the UI)
        → specialist (DINOv2-S + sub-center ArcFace, 1 class per seed) → top-3 seeds + calibrated confidence
```

Why router + specialists? A single model over all 22,022 (skin, seed) classes did well on synthetic
images but not on real screenshots: recognising the skin was the weak link, and the AK-47 part got
worse than the original AK-47 model. Now the two tasks are split: the router has a large, almost
frozen backbone (which generalises best to real images), and each specialist can get as good as
possible on one skin. The AK-47 specialist is exactly the original AK-47 model.

All models are trained only on **synthetic queries**, generated from one reference image per
(skin, seed, view): pseudo-3D first-person renders (a box model for guns, a tilted plate for knives
and gloves), inspect views and close part crops, with stickers, StatTrak, hands, HUD, lighting and
compression. Real screenshots are used only for evaluation.

### Skins

All Case Hardened skins in CS2. Renders come from [dispattern](https://dispattern.com). The catalog
is in [configs/items.yaml](configs/items.yaml). The order is the router's class index, so new skins
are added at the end (and the router is retrained). The file also holds each item kind's detector
prompt (`detect_prompt`). M9 Bayonet and Shadow Daggers have been downloaded and are being added
as skins 23 and 24.

| Kind | Skins | First-person in the generator | References |
|---|---|---|---|
| rifle/pistol/smg | AK-47, Five-SeveN, MAC-10 | box model (AK-47: hand-made parts; others: automatic from measured Top geometry) | Front, Back, Top |
| knife | Bayonet, Bowie, Butterfly, Classic, Falchion, Flip, Gut, Huntsman, Karambit, Kukri, Navaja, Nomad, Paracord, Skeleton, Stiletto, Survival, Talon, Ursus | tilted plate (Front or Back) | Front, Back (Top is rarely used in training) |
| gloves | Hydra Gloves | tilted plate + covering weapon | Front (backs of the hands), Back (palms) |

## Installation

Requires **Python 3.11**.

```bash
uv venv --python 3.11 .venv
# 1) PyTorch – pick the variant for your machine:
#    CPU:     uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu torch torchvision
#    NVIDIA:  uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch torchvision
#    AMD RX 9070 XT (Windows, ROCm):
uv pip install --python .venv/Scripts/python.exe --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
    "torch[device-gfx1201]==2.12.0+rocm7.14.1" "torchvision[device-gfx1201]==0.27.0+rocm7.14.1"
# 2) Everything else
uv pip install --python .venv/Scripts/python.exe -e ".[serve,train,dev]"
```

(Linux/macOS: use `.venv/bin/python` instead of `.venv/Scripts/python.exe`.)

**AMD/ROCm on Windows:** the code automatically picks the GPU with the most memory (otherwise the
integrated Radeon GPU is chosen, and it crashes) and disables MIOpen and fused attention, which
fail on gfx1201 with ROCm 7.14. There is no flash attention, so use the `low` training profile
(see below).

Training data must be in `Learning data/<Skin>_Case_Hardened/{Front,Back,Top}/seed_<N>.webp` and
is downloaded with `python "Learning data/Data_scraper.py"` (about 70,000 images, ~5 GB; it can
resume, and `--only Karambit` downloads a single skin). The code treats the folder as read-only,
and it is not in git.

**Disk space:** `artifacts/refs/` takes about 35 GB, because preprocessing writes uncompressed
memmap stacks for the generator. Inference and the web app only use the display copies and the
masks (< 1 GB).

## Running the program

Requires a trained router (`artifacts/router/router.pt`) and at least one specialist
(`artifacts/specialists/<skin>/`). Run from the repo root:

```powershell
.venv\Scripts\chseed-serve.exe                    # website → http://127.0.0.1:8000
.venv\Scripts\chseed-serve.exe --host 0.0.0.0     # also reachable from other devices on the network
```

Upload a screenshot and choose a **Model** at the top: *Auto* (the router finds the skin) or a
specific specialist. The first analysis after startup takes a few seconds while the models warm
up. The server only sees the specialists that were finished when it started, so restart it after
training new ones.

A single image from the terminal (without the website):

```powershell
.venv\Scripts\chseed-predict.exe --image "screenshot.jpg"                   # Auto
.venv\Scripts\chseed-predict.exe --image "screenshot.jpg" --item karambit   # specific specialist
```

If specialists are missing, train them with `python scripts/train_specialists.py` (see the next
section).

## The full workflow

| Phase | Command | Output |
|---|---|---|
| 0 – data audit | `chseed-audit [--items karambit ...]` | `artifacts/audit/<skin>/report.md`, masks, contact sheets; `artifacts/audit/summary.md` |
| 0 – part annotation (AK-47 only) | `python scripts/draft_parts.py` | `configs/parts.yaml` (other skins get automatic parts) |
| 1 – preprocessing | `chseed-preprocess [--items ...]` | `artifacts/refs/<skin>/` (memmap stacks, masks, `parts.yaml`, display copies) |
| 1 – part check | `python scripts/draw_parts_overlay.py [--items ...]` | `artifacts/audit/<skin>/parts_overlay_*.png` |
| 2 – generator (visual check) | `python scripts/dump_augment_grid.py --n 64 --mode all\|first_person\|inspect\|part_crop [--items ...]` | `artifacts/augment/` |
| 3a – zero-shot baseline | `chseed-eval --baseline --item ak-47 --profile low` | `artifacts/eval/baseline_ak-47.json` |
| 3b – router | `chseed-train-router` | `artifacts/router/router.pt`, `meta.json` (about 30 min) |
| 3c – one specialist | `chseed-train --profile low --item nomad-knife` | `artifacts/runs/<time>_<skin>/`, `artifacts/specialists/<skin>/best.pt` |
| 3c – all specialists | `python scripts/train_specialists.py [--items ...] [--eval]` | trains + calibrates every missing one, one at a time (about 50 min per skin) |
| 3 – curves | `python scripts/plot_training.py artifacts/runs/<run>` | `<run>/curves.png` |
| 6 – calibration | `chseed-build-index --item nomad-knife` · `--all` | `artifacts/specialists/<skin>/index.json` |
| 5 – evaluation | `chseed-eval --pipeline` · `chseed-eval --item nomad-knife` · `chseed-eval --ablations --item ak-47` | `artifacts/eval/pipeline.md/.json`, `specialist_<skin>.json`, `summary.md` |
| 6 – debug | `chseed-predict --image <path> [--item karambit]` | skin + top-3 in the terminal |
| 7/8 – web | `chseed-serve` → http://127.0.0.1:8000 | |

Every command takes `--config configs/default.yaml` (the default). `--profile low` uses the
low-resource profile (ViT-S, 336 px, P=32 × K=2), which is the one trained on the RX 9070 XT.
Relative paths in the config are resolved from the repo root, so the commands work from any folder.

**Where specialists start:** new specialists start from the combined 22-skin model
(`specialist.init` = `artifacts/ckpt/multi_22skins.pt`), which already has class weights for every
skin (top-3 given the skin ≈ 0.87), and are then fine-tuned on one skin only. With `--no-init` they
train from DINOv2. Classes the init model doesn't know are initialised by *imprinting* (the mean
embedding of 2 synthetic samples per class, `artifacts/imprint/`).

**The AK-47 specialist** is the original AK-47 model, imported without further training:
`chseed-train --item ak-47 --import-ckpt artifacts/ckpt/best_ak47.pt` followed by
`chseed-build-index --item ak-47`.

The *without first_person mode* ablation needs an extra run:
`chseed-train --profile low --item ak-47 --no-init --no-first-person --stop-at 5000 --name noFP`.

## The web app

```bash
chseed-serve --host 0.0.0.0 --port 8000
```

- Upload by drag and drop, file picker or paste (Ctrl+V). Only `.jpg`, `.jpeg` and `.png`,
  max 15 MB and 50 megapixels, shortest side ≥ 64 px. Any resolution and aspect ratio works.
- **Model** at the top: *Auto* lets the router choose the specialist. Pick a specialist (e.g.
  *Nomad Knife specialist*) before or after uploading to skip the router; the image is then
  analysed again. Skins without a trained specialist are shown as *not trained yet* and can't be
  selected.
- The image is analysed right away. Above the results you see the recognised skin and the router's
  confidence (or the chosen specialist).
- The frame shows the area that was analysed. Drag it tighter around the skin and press
  **Analyse again**.
- Each result card shows the seed, the relative confidence and the skin's references (guns:
  Front/Back/Top, knives and gloves: Front/Back). Click for a large view.
- A yellow banner appears when the result is uncertain (also when the skin itself is uncertain).

API (errors as `{"error": "..."}`):

- `GET /api/health` → `{"status", "model" (router hash), "specialists", "device"}`
- `GET /api/items` → `[{"id", "name", "kind", "views", "available"}]` (`available` = trained specialist)
- `POST /api/predict` – multipart `file` + optional `crop` as JSON `{"x","y","w","h"}` in original
  pixels + optional `item` (skin id: use that specialist directly; 400 if it isn't trained).
  Response: `item` (`id`, `name`, `probability` – the router's, `null` when the skin was chosen),
  `item_forced`, `item_candidates` (the router's top-3), `specialist`, `specialist_available`,
  `results` (top-3 seeds; empty if the skin has no specialist), `crop_used`, `auto_crop`,
  `low_confidence`, `timing_ms`.
- `GET /api/reference/{item}/{front|back|top}/{seed}` → WebP.

## Docker (CPU)

```bash
docker compose up --build      # http://localhost:8000
```

The image contains only the code and the detector weights. `artifacts/router/`,
`artifacts/specialists/` and `artifacts/refs/` are mounted read-only (see `docker-compose.yml`), so
they have to be built locally first. Training data is not included in the image.

## More test data

- **Real test screenshots with a known skin and seed:** put them in `data/real_test/images/` and add
  a line (with the skin id) to `data/real_test/labels.csv`. See [data/README.md](data/README.md).
  So far there are only 2 AK-47 images – screenshots of knives, gloves and pistols are missing. The
  goal is 50–200 images with mixed first-person/inspect, with and without stickers. They must never
  be used for training or for choosing a checkpoint.
- **Backgrounds:** CS2 map screenshots without weapons in `data/backgrounds/`.
- **Stickers:** PNG with alpha in `data/stickers/`.

Both are optional. If the folders are empty, procedural backgrounds and stickers are used.

## Tests

```bash
pytest
```

Some tests are skipped if `artifacts/refs/` hasn't been built (run `chseed-audit` and
`chseed-preprocess` first).

## Results

Synthetic val: every 4th seed × 3 modes × 22 skins = 16,566 images (never used for training).
Real test: 2 AK-47 screenshots (seed 555 with a sticker, seed 661 with HUD/StatTrak/glove).

**Router** (DINOv2-B, 6000 iterations, about 30 min):

| Synthetic val | Correct skin |
|---|---|
| All | **0.968** |
| First-person / inspect / part crop | 0.996 / 0.948 / 0.961 |
| Real test | **2/2** (p = 0.97 and 0.99 for AK-47) |

The combined 22-skin model scored 0.961 on synthetic val, but got only 1 of the 2 real images right
(Five-SeveN 62 % vs. AK-47 35 % on seed 555), even after the detector fix.

**AK-47 specialist** (the original AK-47 model, `artifacts/ckpt/best_ak47.pt`):

| | Top-1 | Top-3 |
|---|---|---|
| Synthetic val (AK-47) | 0.883 | **0.916** (first-person 1.000 · inspect 0.861 · part crop 0.888) |
| Real test, router → specialist | **2/2** | **2/2** (both seeds at #1) |

For comparison, the combined model reached top-3 0.834 on the AK-47 synthetic val.

**The other specialists** are trained with `python scripts/train_specialists.py` (about 50 min per
skin). They start from the combined model, which is already at top-3 ≈ 0.87 per skin. Numbers for
the whole program are written to `artifacts/eval/pipeline.md` by `chseed-eval --pipeline`.

There are no real screenshots of knives, gloves or pistols yet, so the router and the new
specialists have only been measured on synthetic images for those skins. See "More test data".

## Good to know

- **The side shown in first-person:** right-handed first-person shows the weapon's left side, which
  matches the **Front** reference (assumed to be the same for Five-SeveN and MAC-10; knives and
  gloves are trained with both sides). The top edge of the Top strip borders Back, the bottom edge
  borders Front (measured in Phase 0). Stickers and StatTrak sit on the Front side in game.
- **Detector prompts:** use one phrase per prompt. With `"a gun. a knife. a glove."` Grounding DINO
  found nothing on the real screenshots, and without a crop real top-3 drops from 2/2 to 0/2.
- **Re-ranking:** works on synthetic queries but not on real screenshots, because the domain gap
  between the flat renders and the in-game graphics is too large. It is therefore turned off
  (`retrieval.rerank.enabled`) and is not part of the router/specialist pipeline (the module still
  exists for the ablations). Flip TTA didn't improve top-3 either and is also turned off.
  See `artifacts/eval/summary.md`.
- **Memory during training:** each DataLoader worker uses about 3 GB (commit). Run only one
  training at a time; `scripts/train_specialists.py` does this automatically.
- **CPU speed:** the ROCm build of PyTorch has a slow CPU path (no MKL). Use the official CPU build,
  as the Docker image does, if the app has to run without a GPU.
- **Confidence is relative:** the percentages are split between the top candidates and are not an
  absolute probability that the answer is correct.

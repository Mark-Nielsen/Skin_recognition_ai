Made with Claude Code. It started as one big model meant to recognise every skin pattern, but it didn't work as intended. So it was changed into a model that recognises the skin type and reroutes the image to a specialist for that specific skin. For example, if an image of a Nomad Knife comes in, it first works out that it is a Nomad, and the image is then sent on to the Nomad specialist.

AI explanation of the product:
# chseed – Case Hardened Pattern Finder (CS2)

Upload a CS2 screenshot (`.jpg`/`.png`) of **any Case Hardened skin**. A **router** recognises
which of the 24 skins it is (AK-47, Five-SeveN, MAC-10, Hydra Gloves and 20 knives) and passes the
image on to a **specialist**: a model trained only on that skin's seeds. The specialist answers
with the **3 most likely pattern seeds**, their relative confidence and reference images, so you
can compare for yourself. If you already know the skin, you can pick its specialist directly and
skip the router. The original specification (AK-47 only) is in [SPEC.md](SPEC.md).

```
upload ─┬─ Model: Auto ──→ crop (Grounding DINO "a weapon.") → router (DINOv2-B, 24 skins) ─┐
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

Generator v2 (December 2026) was built from what real screenshots showed: in play view knives are
rotated about −150° with strong perspective (back/inspect views have the blade pointing up), the
metal is darker and more saturated than the flat renders, with bright bevel highlights, and a glove
covers part of the blade. Poses per item kind are set in `configs/items.yaml` (`poses`, `bevel`).

### Skins

All Case Hardened skins in CS2. Renders come from [dispattern](https://dispattern.com). The catalog
is in [configs/items.yaml](configs/items.yaml). The order is the router's class index, so new skins
are added at the end (and the router is retrained). The file also holds each item kind's detector
prompt (`detect_prompt`). Every skin has a trained specialist.

| Kind | Skins | First-person in the generator | References |
|---|---|---|---|
| rifle/pistol/smg | AK-47, Five-SeveN, MAC-10 | box model (AK-47: hand-made parts; others: automatic from measured Top geometry) | Front, Back, Top |
| knife | Bayonet, Bowie, Butterfly, Classic, Falchion, Flip, Gut, Huntsman, Karambit, Kukri, M9 Bayonet, Navaja, Nomad, Paracord, Shadow Daggers, Skeleton, Stiletto, Survival, Talon, Ursus | tilted plate (Front or Back) | Front, Back (Top is rarely used in training) |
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
| 3b – router | `chseed-train-router` | `artifacts/router/router.pt`, `meta.json` (about 35 min) |
| 3c – one specialist | `chseed-train --profile low --item nomad-knife` | `artifacts/runs/<time>_<skin>/`, `artifacts/specialists/<skin>/best.pt` |
| 3c – all specialists | `python scripts/train_specialists.py [--items ...] [--eval]` | trains + calibrates every missing one, one at a time (40–75 min per skin) |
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
embedding of 2 synthetic samples per class, `artifacts/imprint/`). M9 Bayonet and Shadow Daggers
were added after the combined model, so they start from imprinting and train for 12,000 iterations
(`train_specialists.py --items m9-bayonet shadow-daggers --iterations 12000`).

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
  Files named `<seed>_<weapon>[_back|_inspect].jpg` in `Real_examples/` can be imported with
  `python scripts/import_real_examples.py`. There are now 84 real images covering all 24 skins.
  They must never be used for training or for choosing a checkpoint.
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

### Real screenshots (generator v2)

82 real CS2 screenshots of all 24 skins (46 play view, 34 back of the knife, 2 inspect), any image
size. "v1" is the previous generator, "v2" the current one (router and all 24 specialists retrained).

| 82 real images | v1 | v2 |
|---|---|---|
| Router picks the right skin | 20 | **71** |
| Specialist (skin chosen manually): right seed at #1 | 35 | **78** |
| Specialist (skin chosen manually): right seed in top 3 | 44 | **79** |
| Auto (router → specialist): right seed in top 3 | 15 | **68** |

Play view went from 15/46 to 43/46 in top 3 with the right specialist, back views from 27/34 to
34/34. Remaining misses: AK-47 seed 661 (#6), Five-SeveN seed 555 (#11), Stiletto 861 (#4).
The router still confuses MAC-10 in play view with Five-SeveN, the back of the Nomad with the
Butterfly, and some knives held in the hand with Hydra Gloves – pick the skin manually in those
cases. These 82 images were used to find the problems with v1 (pose, metal, gloves), but never for
training or for choosing checkpoints; with only 2–4 images per skin, single results are noisy.

### Synthetic val (generator v1)

The tables below are from the v1 models and the v1 validation set. The v2 validation set
(`artifacts/synthetic_val/multi_336_v2`) is harder and not directly comparable.

Synthetic val: every 4th seed × 3 modes × 24 skins = 18,072 images (never used for training).
Real test: 2 AK-47 screenshots (seed 555 with a sticker, seed 661 with HUD/StatTrak/glove).
Full numbers: `artifacts/eval/pipeline.md` (`chseed-eval --pipeline`).

**Whole program** (router → specialist):

| Synthetic val | Correct skin | Top-3 given correct skin | Top-3 end to end |
|---|---|---|---|
| All | 0.967 | 0.939 | **0.923** |
| First-person | 0.996 | 0.993 | 0.989 |
| Inspect | 0.946 | 0.892 | 0.881 |
| Part crop | 0.959 | 0.930 | 0.900 |
| Real test | **2/2** (p = 0.98 and 0.99) | **2/2** (both seeds at #1) | **2/2** |

The router (DINOv2-B, 6000 iterations, about 35 min) mostly confuses knives with a similar shape:
Nomad ↔ Ursus/Classic, Classic ↔ Nomad/Skeleton, Kukri → Nomad.

**Per skin** (synthetic val, top-3 end to end):

| Skin | Router | Top-3 given skin | Top-3 end to end |
|---|---|---|---|
| Hydra Gloves | 0.999 | 0.996 | **0.996** |
| MAC-10 | 0.991 | 0.984 | 0.983 |
| Five-SeveN | 0.996 | 0.975 | 0.975 |
| M9 Bayonet | 0.973 | 0.972 | 0.963 |
| Huntsman Knife | 0.972 | 0.955 | 0.947 |
| Butterfly Knife | 0.979 | 0.947 | 0.940 |
| Shadow Daggers | 0.977 | 0.944 | 0.939 |
| Talon Knife | 0.981 | 0.939 | 0.936 |
| Navaja Knife | 0.972 | 0.943 | 0.934 |
| Gut Knife | 0.977 | 0.936 | 0.928 |
| Karambit | 0.977 | 0.934 | 0.928 |
| Bowie Knife | 0.975 | 0.931 | 0.926 |
| Falchion Knife | 0.967 | 0.943 | 0.926 |
| AK-47 | 0.981 | 0.916 | 0.916 |
| Kukri Knife | 0.951 | 0.936 | 0.910 |
| Skeleton Knife | 0.948 | 0.931 | 0.903 |
| Survival Knife | 0.952 | 0.923 | 0.903 |
| Bayonet | 0.954 | 0.926 | 0.902 |
| Flip Knife | 0.958 | 0.918 | 0.895 |
| Stiletto Knife | 0.971 | 0.900 | 0.894 |
| Paracord Knife | 0.962 | 0.907 | 0.892 |
| Ursus Knife | 0.950 | 0.916 | 0.883 |
| Nomad Knife | 0.916 | 0.932 | 0.876 |
| Classic Knife | 0.927 | 0.923 | 0.869 |

**Compared with the combined model:** the single 22-skin model scored 0.961 for the skin on
synthetic val, but got only 1 of the 2 real images right (Five-SeveN 62 % vs. AK-47 35 % on seed
555), and its AK-47 top-3 was 0.834. The AK-47 specialist (the original AK-47 model) is at 0.916
and finds both real seeds at #1.

Training took 40–75 min per specialist (8000 iterations; 90–100 min for M9 Bayonet and Shadow
Daggers at 12,000) on the RX 9070 XT.

v2: the specialists were warm-started from v1 and trained 5000 more iterations (M9 Bayonet and
Stiletto 8000), about 35–90 min each, and the router 6000 iterations (55 min).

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
- **Detector boxes:** boxes under 1.5 % of the image (HUD icons, details) are skipped when a larger
  box exists.
- **Memory and stability during training:** each DataLoader worker uses about 3 GB (commit), and
  starting 10 workers at once together with the GPU made the PC hard-reset several times. The
  default is now 6 workers, `scripts/train_specialists.py` pauses 90 s between jobs (`--pause`), and
  checkpoints and `index.json` are written atomically. Run only one training at a time.
- **CPU speed:** the ROCm build of PyTorch has a slow CPU path (no MKL). Use the official CPU build,
  as the Docker image does, if the app has to run without a GPU.
- **Confidence is relative:** the percentages are split between the top candidates and are not an
  absolute probability that the answer is correct.

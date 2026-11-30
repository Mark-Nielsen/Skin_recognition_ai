# chseed – AK-47 | Case Hardened seed-finder

Upload et CS2-screenshot (`.jpg`/`.png`) af en **AK-47 | Case Hardened**. Programmet svarer med
de **3 mest sandsynlige pattern seeds**, deres relative sikkerhed og Front/Back/Top-referencebilleder,
så du selv kan sammenligne. Den fulde specifikation står i [SPEC.md](SPEC.md).

```
upload → validering → våben-crop (Grounding DINO, kan justeres i UI'et)
       → DINOv2 + sub-center ArcFace (1 klasse pr. seed) + flip-TTA → top-K
       → (valgfri re-ranking med lokal feature matching) → kalibreret top-3
```

Modellen trænes udelukkende på **syntetiske queries**, der genereres fra ét referencebillede pr.
(seed, view): pseudo-3D first-person-renders, inspect-views og tætte del-crops med stickers,
StatTrak, hænder, HUD, belysning og kompression. Real-screenshots bruges kun til evaluering.

## Installation

Kræver **Python 3.11**.

```bash
uv venv --python 3.11 .venv
# 1) PyTorch – vælg variant til din maskine:
#    CPU:     uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu torch torchvision
#    NVIDIA:  uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch torchvision
#    AMD RX 9070 XT (Windows, ROCm):
uv pip install --python .venv/Scripts/python.exe --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
    "torch[device-gfx1201]==2.12.0+rocm7.14.1" "torchvision[device-gfx1201]==0.27.0+rocm7.14.1"
# 2) Resten
uv pip install --python .venv/Scripts/python.exe -e ".[serve,train,dev]"
```

(Linux/macOS: brug `.venv/bin/python` i stedet for `.venv/Scripts/python.exe`.)

**AMD/ROCm under Windows:** koden vælger automatisk GPU'en med mest hukommelse (ellers vælges den
integrerede Radeon-GPU, som crasher) og slår MIOpen og fused attention fra, da de fejler på gfx1201
med ROCm 7.14. Der findes ingen flash-attention, så brug træningsprofilen `low` (se nedenfor).

Træningsdata skal ligge i `Learning data/AK-47_Case_Hardened/{Front,Back,Top}/seed_<N>.webp`
(hentes med `Learning data/Data_scraper.py`). Mappen er read-only for koden og er ikke i git.

## Hele flowet

| Fase | Kommando | Output |
|---|---|---|
| 0 – data-audit | `chseed-audit` | `artifacts/audit/report.md`, masker, kontaktark, `examples.png` |
| 0 – del-annotering | `python scripts/draft_parts.py` + `python scripts/draw_parts_overlay.py` | `configs/parts.yaml`, `artifacts/audit/parts_overlay_*.png` |
| 1 – preprocessing | `chseed-preprocess` | `artifacts/refs/` (PNG + memmap-stakke + masker) |
| 2 – generator (visuel kontrol) | `python scripts/dump_augment_grid.py --n 64 --mode all\|first_person\|inspect\|part_crop` | `artifacts/augment/` |
| 3a – zero-shot baseline | `chseed-eval --baseline --profile low` | `artifacts/eval/baseline.json` |
| 3b – træning | `chseed-train --profile low` (`--resume artifacts/runs/<run>/last.pt`) | `artifacts/runs/<tid>/`, `artifacts/ckpt/best.pt` |
| 3 – kurver | `python scripts/plot_training.py artifacts/runs/<run>` | `<run>/curves.png` |
| 6 – index + kalibrering | `chseed-build-index --ckpt artifacts/ckpt/best.pt` | `artifacts/index/meta.json` |
| 5 – evaluering | `chseed-eval --ckpt artifacts/ckpt/best.pt --set both` · `chseed-eval --ablations` | `artifacts/eval/finetuned.json`, `summary.md` |
| 6 – debug | `chseed-predict --image <sti>` | top-3 i terminalen |
| 7/8 – web | `chseed-serve` → http://127.0.0.1:8000 | |

Alle kommandoer tager `--config configs/default.yaml` (standard). `--profile low` bruger
lav-ressource-profilen (ViT-S, 336 px, P=32), som er den, der er trænet på RX 9070 XT.
Relative stier i config fortolkes fra repo-roden, så kommandoerne virker fra enhver mappe.

Ablationen *uden first_person-tilstand* kræver et ekstra run:
`chseed-train --profile low --no-first-person --stop-at 4000 --name noFP`.

## Web-appen

```bash
chseed-serve --host 0.0.0.0 --port 8000
```

- Upload via drag-and-drop, filvælger eller indsæt (Ctrl+V). Kun `.jpg`, `.jpeg` og `.png`,
  maks 15 MB og 50 megapixel, korteste side ≥ 64 px. Alle opløsninger og formater er OK.
- Billedet analyseres straks. Rammen viser det område, der blev analyseret. Træk den tættere
  om våbnet og tryk **Analysér igen**.
- Hvert resultatkort viser seed, relativ sikkerhed og de tre referencer. Det view med flest
  matches er fremhævet, når re-ranking er slået til. Klik for stor visning.
- Et gult banner vises, når resultatet er usikkert.

API: `GET /api/health`, `POST /api/predict` (multipart `file` + valgfri `crop` som JSON
`{"x","y","w","h"}` i originale pixels), `GET /api/reference/{front|back|top}/{seed}`.

## Docker (CPU)

```bash
docker compose up --build      # http://localhost:8000
```

Imaget indeholder kun koden og detektorens vægte. `artifacts/ckpt/best.pt`, `artifacts/index/` og
`artifacts/refs/` mountes read-only (se `docker-compose.yml`), så de skal være bygget lokalt først.
Træningsdata er ikke med i imaget.

## Flere testdata

- **Real-test-screenshots med kendt seed:** læg dem i `data/real_test/images/`, og tilføj en linje i
  `data/real_test/labels.csv`. Se [data/README.md](data/README.md). Målet er 50–200 billeder med
  blandet first-person/inspect, med og uden stickers. De må aldrig bruges til træning eller valg af
  checkpoint.
- **Baggrunde:** CS2-map-screenshots uden våben i `data/backgrounds/`.
- **Stickers:** PNG med alpha i `data/stickers/`.

Begge dele er valgfrie. Er mapperne tomme, bruges procedurale baggrunde og stickers.

## Tests

```bash
pytest
```

Nogle tests springes over, hvis `artifacts/refs/` ikke er bygget (kør `chseed-audit` og
`chseed-preprocess` først).

## Resultater (checkpoint fra iteration 12 000, profil `low`)

| | Top-1 | Top-3 |
|---|---|---|
| Syntetisk val, first-person | 0,990 | **0,999** |
| Syntetisk val, inspect / del-crop | 0,860 / 0,857 | 0,886 / 0,907 |
| Real test (seed 555 med sticker, seed 661 med HUD/StatTrak/handske) | 2/2 | 2/2 |
| Zero-shot DINOv2 (til sammenligning) | 0,002 | 0,006 |

Svartid pr. request: ca. 0,3 s på GPU (RX 9070 XT) og ca. 3 s på CPU (den officielle CPU-build af
PyTorch). Hele ablationstabellen ligger i `artifacts/eval/summary.md`. Real test har kun 2 billeder,
så tilføj gerne flere (se nedenfor).

## Vigtigt at vide

- **Siden i first-person:** højrehåndet first-person viser våbnets venstre side, hvilket svarer til
  **Front**-referencen. Top-strimlens øverste kant støder op til Back, den nederste til Front (målt i
  Fase 0). Sticker og StatTrak sidder in-game på Front-siden.
- **Re-ranking:** virker på syntetiske queries, men ikke på rigtige screenshots, fordi domænegabet
  mellem de flade renders og in-game-grafikken er for stort. Den er derfor slået fra som standard
  (`retrieval.rerank.enabled`). Flip-TTA forbedrede heller ikke top-3 og er også slået fra.
  Se `artifacts/eval/summary.md`.
- **Sæt kun re-ranking til igen sammen med et nyt index:** når `retrieval.rerank.enabled` sættes
  til `true`, skal `chseed-build-index` køres igen, så β kalibreres og referencefeatures precomputes.
- **CPU-hastighed:** ROCm-builden af PyTorch har en langsom CPU-del (ingen MKL). Brug den officielle
  CPU-build, som Docker-imaget gør, hvis appen skal køre uden GPU.
- **Sikkerheden er relativ:** procenterne fordeler sig mellem de bedste kandidater og er ikke en
  absolut sandsynlighed for, at svaret er rigtigt.

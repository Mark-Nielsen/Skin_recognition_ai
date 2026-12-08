Lavet med Claude Code. Startede med en stor model til at genkende alt alle skin patterns, men virkede ikke efter hensigten. Så lavet om til en model som kan genkendte skin type og re route billed til en specialist i bestemte skins. Eksempelvis, hvis der kommer et billed ind af en nomad kniv, så findes der først ud af det er en nomad, og billedet videre sendes til nomad specialist.

Ai forklaring af produktet.
# chseed – Case Hardened Pattern Finder (CS2)

Upload et CS2-screenshot (`.jpg`/`.png`) af et **hvilket som helst Case Hardened-skin**. Programmet
genkender selv, hvilket af de 22 skins det er (AK-47, Five-SeveN, MAC-10, Hydra Gloves og 18 knive),
og svarer med de **3 mest sandsynlige pattern seeds** for skinnet, deres relative sikkerhed og
referencebilleder, så du selv kan sammenligne. Hjemmesiden er på engelsk, så den kan bruges af
internationale brugere. Den oprindelige specifikation (kun AK-47) står i [SPEC.md](SPEC.md).

```
upload → validering → crop (Grounding DINO "a gun. a knife. a glove.", kan justeres i UI'et)
       → DINOv2 + sub-center ArcFace (1 klasse pr. (skin, seed) = 22 022 klasser)
       → skin = skinnet med højeste klassescore (kan vælges manuelt i UI'et)
       → top-3 seeds inden for skinnet → kalibreret sikkerhed
```

Modellen trænes udelukkende på **syntetiske queries**, der genereres fra ét referencebillede pr.
(skin, seed, view): pseudo-3D first-person-renders (kassemodel for våben, skrå plade for knive og
handsker), inspect-views og tætte del-crops med stickers, StatTrak, hænder, HUD, belysning og
kompression. Real-screenshots bruges kun til evaluering.

### Skins

Alle Case Hardened-skins i CS2, som [dispattern](https://dispattern.com) har renders af (22 af 24).
M9 Bayonet og Shadow Daggers findes ikke der og er derfor ikke med. Kataloget står i
[configs/items.yaml](configs/items.yaml) – rækkefølgen er klasse-indekset, så nye skins tilføjes til sidst.

| Kind | Skins | First-person i generatoren | Referencer |
|---|---|---|---|
| rifle/pistol/smg | AK-47, Five-SeveN, MAC-10 | kassemodel (AK-47: håndlavede dele; øvrige: automatisk ud fra målt Top-geometri) | Front, Back, Top |
| knife | Bayonet, Bowie, Butterfly, Classic, Falchion, Flip, Gut, Huntsman, Karambit, Kukri, Navaja, Nomad, Paracord, Skeleton, Stiletto, Survival, Talon, Ursus | skrå plade (Front eller Back) | Front, Back (Top bruges sjældent i træning) |
| gloves | Hydra Gloves | skrå plade + dækkende våben | Front (håndrygge), Back (håndflader) |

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

Træningsdata skal ligge i `Learning data/<Skin>_Case_Hardened/{Front,Back,Top}/seed_<N>.webp`
og hentes med `python "Learning data/Data_scraper.py"` (ca. 65 000 billeder, 4,7 GB; kan genoptages,
`--only Karambit` henter ét skin). Mappen er read-only for koden og er ikke i git.

**Diskplads:** `artifacts/refs/` fylder ca. 32 GB, fordi preprocessing skriver ukomprimerede
memmap-stakke til generatoren (31 GB). Inferens og web bruger kun visningskopierne og maskerne (< 1 GB).

## Hele flowet

| Fase | Kommando | Output |
|---|---|---|
| 0 – data-audit | `chseed-audit [--items karambit ...]` | `artifacts/audit/<skin>/report.md`, masker, kontaktark; `artifacts/audit/summary.md` |
| 0 – del-annotering (kun AK-47) | `python scripts/draft_parts.py` | `configs/parts.yaml` (øvrige skins får automatiske dele) |
| 1 – preprocessing | `chseed-preprocess [--items ...]` | `artifacts/refs/<skin>/` (memmap-stakke, masker, `parts.yaml`, visningskopier) |
| 1 – kontrol af dele | `python scripts/draw_parts_overlay.py [--items ...]` | `artifacts/audit/<skin>/parts_overlay_*.png` |
| 2 – generator (visuel kontrol) | `python scripts/dump_augment_grid.py --n 64 --mode all\|first_person\|inspect\|part_crop [--items ...]` | `artifacts/augment/` |
| 3a – zero-shot baseline | `chseed-eval --baseline --profile low` | `artifacts/eval/baseline.json` |
| 3b – træning | `chseed-train --profile low --init artifacts/ckpt/best_ak47.pt --name multi` | `artifacts/runs/<tid>/`, `artifacts/ckpt/best.pt` |
| 3 – kurver | `python scripts/plot_training.py artifacts/runs/<run>` | `<run>/curves.png` |
| 6 – index + kalibrering | `chseed-build-index --ckpt artifacts/ckpt/best.pt` | `artifacts/index/meta.json` |
| 5 – evaluering | `chseed-eval --ckpt artifacts/ckpt/best.pt --set both` · `chseed-eval --ablations` | `artifacts/eval/finetuned.json`, `summary.md` |
| 6 – debug | `chseed-predict --image <sti> [--item karambit]` | skin + top-3 i terminalen |
| 7/8 – web | `chseed-serve` → http://127.0.0.1:8000 | |

Alle kommandoer tager `--config configs/default.yaml` (standard). `--profile low` bruger
lav-ressource-profilen (ViT-S, 336 px, P=32), som er den, der er trænet på RX 9070 XT.
Relative stier i config fortolkes fra repo-roden, så kommandoerne virker fra enhver mappe.

Ablationen *uden first_person-tilstand* kræver et ekstra run:
`chseed-train --profile low --init artifacts/ckpt/best_ak47.pt --no-first-person --stop-at 5000 --name noFP`.

`--init` starter fra AK-47-modellen (`artifacts/ckpt/best_ak47.pt`): backbone og AK-47's 1001
klassevægte kopieres, og de 21 021 nye klasser initialiseres ved *imprinting* (gennemsnitlig
embedding af 2 syntetiske samples pr. klasse, `artifacts/imprint/`). Uden `--init` trænes fra DINOv2.

## Web-appen

```bash
chseed-serve --host 0.0.0.0 --port 8000
```

- Upload via drag-and-drop, filvælger eller indsæt (Ctrl+V). Kun `.jpg`, `.jpeg` og `.png`,
  maks 15 MB og 50 megapixel, korteste side ≥ 64 px. Alle opløsninger og formater er OK.
- Billedet analyseres straks. Øverst vises det genkendte skin og dets sikkerhed. Er det forkert,
  vælges det rigtige i dropdown-menuen (*Wrong skin?*), og billedet analyseres igen for det skin.
- Rammen viser det område, der blev analyseret. Træk den tættere om skinnet og tryk **Analyse again**.
- Hvert resultatkort viser seed, relativ sikkerhed og skinnets referencer (våben: Front/Back/Top,
  knive og handsker: Front/Back). Klik for stor visning.
- Et gult banner vises, når resultatet er usikkert (også når skinnet er usikkert).

API (fejlbeskeder på engelsk som `{"error": "..."}`):

- `GET /api/health`
- `GET /api/items` → `[{"id", "name", "kind", "views"}]`
- `POST /api/predict` – multipart `file` + valgfri `crop` som JSON `{"x","y","w","h"}` i originale
  pixels + valgfri `item` (skin-id, springer skin-genkendelsen over). Svar: `item` (`id`, `name`,
  `probability`), `item_forced`, `item_candidates` (top-3 skins), `results` (top-3 seeds),
  `crop_used`, `auto_crop`, `low_confidence`, `timing_ms`.
- `GET /api/reference/{item}/{front|back|top}/{seed}` → WebP.

## Docker (CPU)

```bash
docker compose up --build      # http://localhost:8000
```

Imaget indeholder kun koden og detektorens vægte. `artifacts/ckpt/best.pt`, `artifacts/index/` og
`artifacts/refs/` mountes read-only (se `docker-compose.yml`), så de skal være bygget lokalt først.
Træningsdata er ikke med i imaget.

## Flere testdata

- **Real-test-screenshots med kendt skin og seed:** læg dem i `data/real_test/images/`, og tilføj en
  linje (med skin-id) i `data/real_test/labels.csv`. Se [data/README.md](data/README.md). Der er
  indtil videre kun 2 AK-47-billeder – screenshots af knive, handsker og pistoler mangler. Målet er 50–200 billeder med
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

## Resultater (samlet model, 22 skins / 22 022 klasser, 50 000 iterationer, profil `low`)

Syntetisk val: hver 4. seed × 3 tilstande × 22 skins = 16 566 billeder. "Skin" er andelen, hvor
skinnet genkendes korrekt. "Top-3 | skin" er top-3 for seedet, når skinnet er rigtigt.

| Syntetisk val | Skin | Top-1 | Top-3 | Top-3 \| skin |
|---|---|---|---|---|
| Alle | 0,961 | 0,814 | **0,866** | 0,873 |
| First-person | 0,998 | 0,964 | **0,983** | 0,984 |
| Inspect | 0,943 | 0,823 | 0,846 | 0,851 |
| Del-crop | 0,943 | 0,656 | 0,769 | 0,786 |

Top-3 pr. skin ligger mellem 0,80 (Stiletto) og 0,95 (Hydra-handsker). Se `synthetic_by_item` i
`artifacts/eval/finetuned.json`. Index-kalibrering: T_item = 0,61, T = 0,58, β = 0 (re-ranking er slået fra).

**Real test (2 AK-47-screenshots): 0/2.** Den samlede model gætter forkert skin på begge
(Paracord Knife / MAC-10), og selv med AK-47 tvunget rammer den ikke seedet. Den gamle model,
der kun var trænet på AK-47 (`artifacts/ckpt/best_ak47.pt`, 1 001 klasser), ramte 2/2 med top-3.
Den syntetiske træning dækker altså ikke domænegabet til rigtige in-game-billeder godt nok, når
der skal skelnes mellem 22 skins. Der er brug for flere rigtige testbilleder og bedre augmentering
(se "Flere testdata"), før tallene på rigtige screenshots er til at stole på.

Tider fra `chseed-predict` (første kald, RX 9070 XT): klassifikation ca. 0,6 s og detektor ca. 8 s
(inkl. opvarmning). Hele evalueringen ligger i `artifacts/eval/finetuned.json`.

## Vigtigt at vide

- **Siden i first-person:** højrehåndet first-person viser våbnets venstre side, hvilket svarer til
  **Front**-referencen (antaget ens for Five-SeveN og MAC-10; knive og handsker trænes med begge sider). Top-strimlens øverste kant støder op til Back, den nederste til Front (målt i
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

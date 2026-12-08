Lavet med Claude Code. Startede med en stor model til at genkende alt alle skin patterns, men virkede ikke efter hensigten. Så lavet om til en model som kan genkendte skin type og re route billed til en specialist i bestemte skins. Eksempelvis, hvis der kommer et billed ind af en nomad kniv, så findes der først ud af det er en nomad, og billedet videre sendes til nomad specialist.

Ai forklaring af produktet.
# chseed – Case Hardened Pattern Finder (CS2)

Upload et CS2-screenshot (`.jpg`/`.png`) af et **hvilket som helst Case Hardened-skin**. En
**router** genkender, hvilket af de 22 skins det er (AK-47, Five-SeveN, MAC-10, Hydra Gloves og 18
knive), og sender billedet videre til en **specialist**: en model, der kun er trænet på det skins
seeds. Specialisten svarer med de **3 mest sandsynlige pattern seeds**, deres relative sikkerhed og
referencebilleder, så du selv kan sammenligne. Kender du skinnet, kan du vælge specialisten direkte
og springe routeren over. Hjemmesiden er på engelsk. Den oprindelige specifikation (kun AK-47)
står i [SPEC.md](SPEC.md).

```
upload ─┬─ Model: Auto ──→ crop (Grounding DINO "a weapon.") → router (DINOv2-B, 22 skins) ─┐
        └─ Model: <skin> specialist ──────────────────────────────────────────────────────┤
                                                                                           ▼
        crop med skinnets egen prompt ("a rifle.", "a knife.", "a glove." …; kan justeres i UI'et)
        → specialist (DINOv2-S + sub-center ArcFace, 1 klasse pr. seed) → top-3 seeds + kalibreret sikkerhed
```

Hvorfor router + specialister? En samlet model over alle 22 022 (skin, seed)-klasser ramte godt på
syntetiske billeder, men ikke på rigtige screenshots: skin-genkendelsen var det svage led, og
AK-47-delen blev ringere end den oprindelige AK-47-model. Nu er de to opgaver delt: routeren har
en stor, næsten frossen backbone (den generaliserer bedst til rigtige billeder), og hver specialist
kan blive så god som muligt på ét skin. AK-47-specialisten er præcis den oprindelige AK-47-model.

Alle modeller trænes udelukkende på **syntetiske queries**, der genereres fra ét referencebillede pr.
(skin, seed, view): pseudo-3D first-person-renders (kassemodel for våben, skrå plade for knive og
handsker), inspect-views og tætte del-crops med stickers, StatTrak, hænder, HUD, belysning og
kompression. Real-screenshots bruges kun til evaluering.

### Skins

Alle Case Hardened-skins i CS2, som [dispattern](https://dispattern.com) har renders af (22 af 24).
M9 Bayonet og Shadow Daggers findes ikke der og er derfor ikke med. Kataloget står i
[configs/items.yaml](configs/items.yaml) – rækkefølgen er routerens klasse-indeks, så nye skins tilføjes til
sidst (og routeren trænes igen). Her står også hver slags genstands detektor-prompt (`detect_prompt`).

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

## Kør programmet

Kræver en trænet router (`artifacts/router/router.pt`) og mindst én specialist
(`artifacts/specialists/<skin>/`). Kør fra repo-roden:

```powershell
.venv\Scripts\chseed-serve.exe                    # hjemmesiden → http://127.0.0.1:8000
.venv\Scripts\chseed-serve.exe --host 0.0.0.0     # også tilgængelig fra andre enheder på netværket
```

Upload et screenshot, og vælg **Model** øverst: *Auto* (routeren finder skinnet) eller en bestemt
specialist. Første analyse efter start tager nogle sekunder, mens modellerne varmes op. Serveren
ser kun de specialister, der var færdige, da den startede, så genstart den, når nye er trænet.

Ét billede fra terminalen (uden hjemmesiden):

```powershell
.venv\Scripts\chseed-predict.exe --image "screenshot.jpg"                   # Auto
.venv\Scripts\chseed-predict.exe --image "screenshot.jpg" --item karambit   # bestemt specialist
```

Mangler der specialister, trænes de med `python scripts/train_specialists.py` (se næste afsnit).

## Hele flowet

| Fase | Kommando | Output |
|---|---|---|
| 0 – data-audit | `chseed-audit [--items karambit ...]` | `artifacts/audit/<skin>/report.md`, masker, kontaktark; `artifacts/audit/summary.md` |
| 0 – del-annotering (kun AK-47) | `python scripts/draft_parts.py` | `configs/parts.yaml` (øvrige skins får automatiske dele) |
| 1 – preprocessing | `chseed-preprocess [--items ...]` | `artifacts/refs/<skin>/` (memmap-stakke, masker, `parts.yaml`, visningskopier) |
| 1 – kontrol af dele | `python scripts/draw_parts_overlay.py [--items ...]` | `artifacts/audit/<skin>/parts_overlay_*.png` |
| 2 – generator (visuel kontrol) | `python scripts/dump_augment_grid.py --n 64 --mode all\|first_person\|inspect\|part_crop [--items ...]` | `artifacts/augment/` |
| 3a – zero-shot baseline | `chseed-eval --baseline --item ak-47 --profile low` | `artifacts/eval/baseline_ak-47.json` |
| 3b – router | `chseed-train-router` | `artifacts/router/router.pt`, `meta.json` (ca. 30 min) |
| 3c – én specialist | `chseed-train --profile low --item nomad-knife` | `artifacts/runs/<tid>_<skin>/`, `artifacts/specialists/<skin>/best.pt` |
| 3c – alle specialister | `python scripts/train_specialists.py [--items ...] [--eval]` | træner + kalibrerer alle manglende, én ad gangen (ca. 50 min pr. skin) |
| 3 – kurver | `python scripts/plot_training.py artifacts/runs/<run>` | `<run>/curves.png` |
| 6 – kalibrering | `chseed-build-index --item nomad-knife` · `--all` | `artifacts/specialists/<skin>/index.json` |
| 5 – evaluering | `chseed-eval --pipeline` · `chseed-eval --item nomad-knife` · `chseed-eval --ablations --item ak-47` | `artifacts/eval/pipeline.md/.json`, `specialist_<skin>.json`, `summary.md` |
| 6 – debug | `chseed-predict --image <sti> [--item karambit]` | skin + top-3 i terminalen |
| 7/8 – web | `chseed-serve` → http://127.0.0.1:8000 | |

Alle kommandoer tager `--config configs/default.yaml` (standard). `--profile low` bruger
lav-ressource-profilen (ViT-S, 336 px, P=32 × K=2), som er den, der er trænet på RX 9070 XT.
Relative stier i config fortolkes fra repo-roden, så kommandoerne virker fra enhver mappe.

**Specialisternes startpunkt:** nye specialister starter fra den samlede 22-skins-model
(`specialist.init` = `artifacts/ckpt/multi_22skins.pt`), som allerede har klassevægte for alle
skins (top-3 | skin ≈ 0,87), og fintunes derefter kun på ét skin. Med `--no-init` trænes fra
DINOv2; klasser, som init-modellen ikke kender, initialiseres ved *imprinting* (gennemsnitlig
embedding af 2 syntetiske samples pr. klasse, `artifacts/imprint/`).

**AK-47-specialisten** er den oprindelige AK-47-model, importeret uden ny træning:
`chseed-train --item ak-47 --import-ckpt artifacts/ckpt/best_ak47.pt` og derefter
`chseed-build-index --item ak-47`.

Ablationen *uden first_person-tilstand* kræver et ekstra run:
`chseed-train --profile low --item ak-47 --no-init --no-first-person --stop-at 5000 --name noFP`.

## Web-appen

```bash
chseed-serve --host 0.0.0.0 --port 8000
```

- Upload via drag-and-drop, filvælger eller indsæt (Ctrl+V). Kun `.jpg`, `.jpeg` og `.png`,
  maks 15 MB og 50 megapixel, korteste side ≥ 64 px. Alle opløsninger og formater er OK.
- **Model** øverst: *Auto* lader routeren vælge specialisten. Vælg en specialist (fx *Nomad Knife
  specialist*) før eller efter upload for at springe routeren over; billedet analyseres så igen.
  Skins uden trænet specialist står som *not trained yet* og kan ikke vælges.
- Billedet analyseres straks. Over resultaterne vises det genkendte skin og routerens sikkerhed
  (eller den valgte specialist).
- Rammen viser det område, der blev analyseret. Træk den tættere om skinnet og tryk **Analyse again**.
- Hvert resultatkort viser seed, relativ sikkerhed og skinnets referencer (våben: Front/Back/Top,
  knive og handsker: Front/Back). Klik for stor visning.
- Et gult banner vises, når resultatet er usikkert (også når skinnet er usikkert).

API (fejlbeskeder på engelsk som `{"error": "..."}`):

- `GET /api/health` → `{"status", "model" (router-hash), "specialists", "device"}`
- `GET /api/items` → `[{"id", "name", "kind", "views", "available"}]` (`available` = trænet specialist)
- `POST /api/predict` – multipart `file` + valgfri `crop` som JSON `{"x","y","w","h"}` i originale
  pixels + valgfri `item` (skin-id: brug den specialist direkte; 400, hvis den ikke er trænet). Svar:
  `item` (`id`, `name`, `probability` – routerens, `null` når skinnet er valgt), `item_forced`,
  `item_candidates` (routerens top-3), `specialist`, `specialist_available`, `results` (top-3 seeds;
  tom, hvis skinnet ingen specialist har), `crop_used`, `auto_crop`, `low_confidence`, `timing_ms`.
- `GET /api/reference/{item}/{front|back|top}/{seed}` → WebP.

## Docker (CPU)

```bash
docker compose up --build      # http://localhost:8000
```

Imaget indeholder kun koden og detektorens vægte. `artifacts/router/`, `artifacts/specialists/` og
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

## Resultater

Syntetisk val: hver 4. seed × 3 tilstande × 22 skins = 16 566 billeder (aldrig brugt til træning).
Real test: 2 AK-47-screenshots (seed 555 med sticker, seed 661 med HUD/StatTrak/handske).

**Router** (DINOv2-B, 6000 iterationer, ca. 30 min):

| Syntetisk val | Skin rigtigt |
|---|---|
| Alle | **0,968** |
| First-person / inspect / del-crop | 0,996 / 0,948 / 0,961 |
| Real test | **2/2** (p = 0,97 og 0,99 for AK-47) |

Den samlede 22-skins-model ramte 0,961 syntetisk, men kun 1 af de 2 rigtige billeder (Five-SeveN
62 % mod AK-47 35 % på seed 555), også efter detektor-rettelsen.

**AK-47-specialist** (den oprindelige AK-47-model, `artifacts/ckpt/best_ak47.pt`):

| | Top-1 | Top-3 |
|---|---|---|
| Syntetisk val (AK-47) | 0,883 | **0,916** (first-person 1,000 · inspect 0,861 · del-crop 0,888) |
| Real test, router → specialist | **2/2** | **2/2** (begge seeds som #1) |

Til sammenligning: den samlede model gav top-3 0,834 på AK-47's syntetiske val.

**De øvrige 21 specialister** trænes med `python scripts/train_specialists.py` (ca. 50 min pr.
skin). De starter fra den samlede model, som allerede ligger på top-3 ≈ 0,87 pr. skin. Tallene for
hele programmet skrives til `artifacts/eval/pipeline.md` med `chseed-eval --pipeline`.

Der findes endnu ingen rigtige screenshots af knive, handsker eller pistoler, så routeren og de nye
specialister er kun målt på syntetiske billeder for de skins. Se "Flere testdata".

## Vigtigt at vide

- **Siden i first-person:** højrehåndet first-person viser våbnets venstre side, hvilket svarer til
  **Front**-referencen (antaget ens for Five-SeveN og MAC-10; knive og handsker trænes med begge sider). Top-strimlens øverste kant støder op til Back, den nederste til Front (målt i
  Fase 0). Sticker og StatTrak sidder in-game på Front-siden.
- **Detektor-prompts:** brug én frase pr. prompt. Med `"a gun. a knife. a glove."` fandt Grounding
  DINO intet på de rigtige screenshots, og uden crop falder real top-3 fra 2/2 til 0/2.
- **Re-ranking:** virker på syntetiske queries, men ikke på rigtige screenshots, fordi domænegabet
  mellem de flade renders og in-game-grafikken er for stort. Den er derfor slået fra
  (`retrieval.rerank.enabled`) og indgår ikke i router/specialist-pipelinen (modulet findes stadig
  til ablationerne). Flip-TTA forbedrede heller ikke top-3 og er også slået fra.
  Se `artifacts/eval/summary.md`.
- **Hukommelse under træning:** hver DataLoader-worker bruger ca. 3 GB (commit). Kør kun én
  træning ad gangen; `scripts/train_specialists.py` gør det automatisk.
- **CPU-hastighed:** ROCm-builden af PyTorch har en langsom CPU-del (ingen MKL). Brug den officielle
  CPU-build, som Docker-imaget gør, hvis appen skal køre uden GPU.
- **Sikkerheden er relativ:** procenterne fordeler sig mellem de bedste kandidater og er ikke en
  absolut sandsynlighed for, at svaret er rigtigt.

# SPEC: CS2 AK-47 | Case Hardened – Pattern/Seed-genkendelse

> Specifikation til Claude Code. Læs hele dokumentet før du skriver kode.
> Arbejd i faserne i afsnit 7. **Stop og rapportér efter Fase 0 og Fase 3**, og vent på brugerens go, før du fortsætter.

---

## 1. Formål

En webapplikation, hvor brugeren uploader et in-game screenshot (`.jpg`, `.jpeg` eller `.png`) af en **AK-47 | Case Hardened** fra CS2. Systemet returnerer de **3 mest sandsynlige pattern seeds** med relativ sikkerhed og referencebilleder, så brugeren selv kan sammenligne.

Ikke-mål (skal IKKE bygges nu): andre skins/våben, float/wear-estimering, brugerkonti/database, video-input.

---

## 2. Domæneviden

1. **Seed bestemmer kun teksturens placering.** Alle seeds bruger samme Case Hardened-tekstur. Seed bestemmer offset/rotation på våbnet. Det er **placeringen af blå/guld/lilla områder**, der adskiller seeds. Det er et fine-grained problem med et **lukket sæt** klasser (alle seeds er kendte på forhånd).
2. **Farvefordeling er identitet.** Om en region er blå eller guld afgør seed. Global belysning/farvetone må variere (se 3.3), men augmentation må aldrig flytte blå ↔ guld eller ændre farve lokalt i dele af våbnet.
3. **Kun ét referencebillede pr. (seed, view).** Generalisering skal komme fra en stærk pretrained backbone og en realistisk syntetisk query-generator. Generatoren er den vigtigste komponent i projektet.
4. **Stickers, StatTrak-modul, hænder/handsker og HUD** dækker dele af våbnet. Systemet skal give korrekt resultat på trods af dette.

---

## 3. Data og observationer fra eksemplerne

### 3.1 Træningsdata (findes allerede)
Data ligger i projektets rod:
```
<repo-rod>/Learning data/AK-47_Case_Hardened/
├── Front/seed_<N>.webp
├── Back/seed_<N>.webp
└── Top/seed_<N>.webp
```
- `Front/seed_661.webp`, `Back/seed_661.webp` og `Top/seed_661.webp` er samme skin set fra tre vinkler.
- **Stien indeholder et mellemrum** (`Learning data`). Brug `pathlib.Path`, og citér stien i shell-kommandoer.
- Internt normaliseres view-navne til `front`/`back`/`top`. Fejl tydeligt, hvis en mappe mangler.
- Seed-listen **udledes af filnavnene** (regex `seed_(\d+)\.webp`), ikke hardcodet. Forventet 0–1000, men det verificeres.
- `data.root: "Learning data/AK-47_Case_Hardened"` i config, relativt til repo-roden. Absolutte stier skal også virke.
- `Learning data/` er **read-only** for koden og skal i `.gitignore` og `.dockerignore`.

### 3.2 Målt på eksemplerne (seed 555 og 661) – verificér for ALLE seeds i Fase 0
| | Back | Front | Top |
|---|---|---|---|
| Format | WEBP, RGBA | WEBP, RGBA | WEBP, RGBA |
| Størrelse | 1346×400 | 1349×396 | 1399×130 |
| Baggrund | transparent (alpha=0) | transparent | transparent |
| Forgrund | ~29 % af pixels | ~29 % | ~37 % |
| Orientering | løb mod **højre** | løb mod **venstre** | løb mod **venstre**, tynd strimmel set ovenfra |

Vigtige konsekvenser:
- **Masker kommer fra alpha-kanalen.** Brug ikke hvid-tærskel. ~1–2 % af pixels har semi-transparente kanter.
- **Silhuetten er pixel-identisk på tværs af seeds inden for samme view** (maske-IoU = 1,000 mellem 555 og 661 i alle tre views). Våbnets geometri ligger altså fast, og kun teksturen ændrer sig. Det udnyttes til:
  - **Én del-annotering pr. view**, der gælder for alle seeds (se 7, Fase 0 → `configs/parts.yaml`).
  - **En informationsmaske pr. view:** kun ~50 % af forgrundspixels er forskellige mellem 555 og 661. Resten (træskæfte, greb, træ-handguard osv.) er ens for alle seeds og bærer ingen information.
- **Referencerne er flade, lyse og pastelagtige renders** med næsten ingen spejlinger. In-game ser helt anderledes ud: metallisk, med refleksioner og kontrast. Der er altså et stort domænegab, som generatoren skal dække.

### 3.3 In-game-eksemplerne (det brugere vil sende)
**`seed_555-ingame`** (1024×576, JPEG-indhold selvom brugeren kaldte den `.webp` – læs format ud fra indholdet, ikke endelsen):
- First-person, højrehåndet viewmodel. Våbnet sidder nederst til højre og peger ind i billedet mod venstre/op.
- Synligt: hovedsageligt **dust cover/receiver (oversiden + den side, der svarer til `Back`)**, handguard, løb og sigte. Skæfte og magasin er stort set ude af billedet.
- **Holo-sticker på receiver-siden** (Back), en hånd om handguarden, map-baggrund og kraftigt perspektiv.

**`seed_661-ingame`** (1439×1439, spectator-screenshot):
- First-person tæt på. Dust cover fylder meget af billedet med stærk forkortning (den bageste del er tæt på kameraet og meget stor).
- **HUD ligger oven på våbnet** (bundpanel med spillernavn, "StatTrak™ AK-47 Case Hardened", ammo "30 | 90"), plus scoreboard øverst og crosshair.
- **StatTrak-modul** (orange tæller) på receiver-siden og **blå handske**, som ligger op ad blå tekstur.
- Farverne er markant mere afmættede og har et **turkis/cyan stik** i forhold til referencens klare blå. Guld er stadig guld.

**Input varierer:** brugerbilleder kan have enhver opløsning og ethvert billedformat (fx 16:9, 1:1, 4:3, crops, skærmbilleder af streams). **Antag aldrig en fast størrelse eller placering.** Også inspect-screenshots (F-tasten), hvor man ser Front, Back eller Top mere direkte, skal understøttes.

### 3.4 Real test-sæt
```
data/real_test/
├── images/seed_555-ingame.jpg
├── images/seed_661-ingame.webp
└── labels.csv
```
`labels.csv` (kolonner: `filename,seed,mode,has_sticker,notes`, hvor `mode` ∈ `first_person|inspect|other`):
```
filename,seed,mode,has_sticker,notes
seed_555-ingame.jpg,555,first_person,1,holo sticker on Back side + hand
seed_661-ingame.webp,661,first_person,0,spectator HUD over weapon + StatTrak + blue glove
```
- Bruges **kun til evaluering**. Formater åbnes ud fra indholdet (webp er tilladt her internt).
- README skal forklare, hvordan brugeren tilføjer flere screenshots med kendt seed. Målet er 50–200 billeder med blandet first-person/inspect, med og uden stickers.

### 3.5 Valgfrie hjælpedata
- `data/backgrounds/`: CS2-map-screenshots uden våben til compositing. Hvis mappen er tom, bruges procedurale baggrunde.
- `data/stickers/`: PNG-stickers med alpha. Hvis mappen er tom, bruges procedurale stickers (inkl. holo-look).

---

## 4. Overordnet løsning

```
upload → validering → EXIF/RGB → våben-crop (auto, kan justeres af bruger)
      → seed-klassifikator (DINOv2 + sub-center ArcFace, 1 klasse pr. seed) + flip-TTA
      → top-K kandidater (K=20)
      → re-ranking: lokal feature matching mod kandidaternes Front/Back/Top-referencer
      → kalibreret score → top-3
```

- **Klasser = seeds** (ca. 1001). Sub-center ArcFace med `k=4` sub-centre tillader flere "udseender" pr. seed (forskellige views/kombinationer), uden at Front og Back tvinges til samme embedding.
- **Træningsdata = syntetiske queries** genereret fra referencerne (Fase 2), inkl. **pseudo-3D first-person-composites**, der kombinerer Top- og Back-tekstur på en virtuel receiver-boks set i perspektiv.
- **Re-ranking** verificerer kandidaterne geometrisk mod referencerne. Det er robust over for okklusion, fordi en sticker blot fjerner nogle matches. Det slås fra som default, hvis ablationen viser, at det ikke hjælper.

---

## 5. Teknologivalg

| Område | Valg |
|---|---|
| Sprog | Python 3.11 |
| DL | PyTorch 2.x + `timm` |
| Backbone | `vit_small_patch14_dinov2.lvd142m` (default) / `vit_base_patch14_dinov2.lvd142m` (GPU ≥ 12 GB) |
| Lokal matching | `kornia`: DISK + LightGlue. Alternativ i ablation: `kornia.feature.LoFTR`. Geometri: `cv2.findHomography` (USAC_MAGSAC) |
| Våben-detektion | `transformers`: `IDEA-Research/grounding-dino-tiny`, prompt `"a rifle."` |
| Billed-IO | Pillow (+ `pillow` webp-support), OpenCV til warps |
| Backend | FastAPI + Uvicorn |
| Frontend | Én statisk side: HTML + vanilla JS + CSS, `cropperjs` via CDN, intet build-step |
| Config | YAML + pydantic |
| Logging | CSV + TensorBoard |
| Tests | pytest |
| Deploy | Dockerfile (CPU-inferens) + docker-compose |

Hold koden minimal og eksplicit. Ingen ekstra frameworks eller features ud over spec'en.

---

## 6. Repo-struktur

```
<repo-rod>/
├── Learning data/                 # FINDES – read-only, gitignored
│   └── AK-47_Case_Hardened/{Front,Back,Top}/seed_<N>.webp
├── README.md
├── requirements.txt / pyproject.toml
├── configs/
│   ├── default.yaml
│   └── parts.yaml                 # del-annotering pr. view (Fase 0)
├── data/                          # gitignored undtagen README
│   ├── real_test/
│   ├── backgrounds/
│   └── stickers/
├── artifacts/                     # gitignored
├── src/chseed/
│   ├── config.py
│   ├── io.py                      # robust billedindlæsning (format fra indhold, EXIF, alpha)
│   ├── data/
│   │   ├── audit.py               # Fase 0
│   │   ├── preprocess.py          # Fase 1
│   │   ├── parts.py               # load/brug af parts.yaml + informationsmasker
│   │   ├── fp_render.py           # Fase 2: pseudo-3D first-person-composites
│   │   ├── augment.py             # Fase 2: fælles fotometri/okklusion/HUD/baggrund
│   │   └── dataset.py             # uendeligt syntetisk datasæt + PK-sampler
│   ├── model/{embedder.py, losses.py, train.py}
│   ├── retrieval/{detect.py, rerank.py, index.py, predict.py}
│   ├── eval/{synthetic_val.py, evaluate.py}
│   └── web/{app.py, validation.py, static/}
├── scripts/
│   ├── dump_augment_grid.py
│   └── draw_parts_overlay.py
├── tests/
├── Dockerfile
└── docker-compose.yml
```

CLI:
```
chseed-audit        --config configs/default.yaml
chseed-preprocess   --config ...
chseed-train        --config ... [--resume ckpt]
chseed-build-index  --config ... --ckpt artifacts/ckpt/best.pt
chseed-eval         --config ... --ckpt ... --set synthetic|real|both [--no-rerank] [--no-tta] [--no-detector]
chseed-predict      --config ... --image <sti>      # debug, printer top-3
chseed-serve        --config ...
```

---

## 7. Faser

### Fase 0 – Data-audit + del-annotering (STOP og rapportér)

`chseed-audit` → `artifacts/audit/report.md` + `report.json`:
1. Antal filer pr. view, seed-interval, **manglende seeds pr. view**, dubletter og ulæselige filer.
2. For hvert view: er **alle** filer RGBA med samme størrelse? Beregn en template-maske (median af alpha > 127) og **IoU for hver seed mod templaten**. List alle seeds med IoU < 0,99. Hvis der er afvigere, registreres de til templaten med ECC/fasekorrelation i Fase 1, og det rapporteres.
3. **Informationsmaske pr. view:** per-pixel standardafvigelse af RGB på tværs af alle seeds (inden for masken). Tærskel → `artifacts/audit/info_mask_<view>.png` + heatmap. Rapportér andelen af informative pixels.
4. Kontaktark med 16 tilfældige seeds pr. view.
5. **Draft af `configs/parts.yaml`:** polygoner i pixelkoordinater pr. view (gælder for alle seeds). Mindst:
   - `back`: `receiver_side` (dust cover + receiver-side), `handguard_side`, `barrel_side`, `magazine`, `stattrak_zone` (hvor StatTrak-modulet sidder in-game, estimeret ud fra `seed_661-ingame`)
   - `front`: samme dele
   - `top`: `receiver_top`, `handguard_top`, `barrel_top`
   - Ikke-informative dele (`stock`, `grip`, træ-handguard) markeres `informative: false`.
   - Lav draften ud fra masker, informationsmasken og visuel inspektion. Gem `artifacts/audit/parts_overlay_<view>.png` (`scripts/draw_parts_overlay.py`).
6. **Geometrisk sammenhæng Top ↔ Back** (nødvendig for Fase 2):
   - Skal Top spejles vandret, så løbet peger samme vej som i Back? (Forventet: ja, Top peger mod venstre og Back mod højre.)
   - Hvilken lang kant af Top-strimlen støder op til Back-siden? Forventet ud fra ladehåndtagets placering: billedets **nederste** kant i Top = Back-siden, men dette er **ikke** verificeret.
   - Hvor meget skal Top og Back skaleres for at have samme længdeskala (forskellig billedbredde)?
   - Verificér med evidens: sammenlign fx med `seed_555-ingame` og `seed_661-ingame` (hvilken farvefordeling ses på dust cover-oversiden vs. siden). Er du i tvivl, så spørg brugeren i rapporten.
7. `artifacts/audit/examples.png`: hvert real-test-billede side om side med de korrekte Front/Back/Top-referencer.

**Rapportér:** opsummering, afvigelser fra afsnit 3.2, parts-overlays og konklusion på punkt 6. Vent på brugerens godkendelse af `parts.yaml` før Fase 1.

### Fase 1 – Preprocessing af referencer
For hvert (seed, view):
1. Load RGBA. Maske = alpha (semi-transparente kanter bevares som blød alpha).
2. Registrér til view-templaten, hvis IoU < 0,99 (Fase 0).
3. Gem `artifacts/refs/<view>/seed_<N>.png` (RGBA, uændret geometri). Ingen crop – geometrien skal forblive identisk med `parts.yaml`.
4. Gem `artifacts/refs/meta.json` og informationsmaskerne `artifacts/refs/info_mask_<view>.png`.

Accept: alle referencer behandlet, ingen tomme masker, alle registrerede seeds har IoU ≥ 0,99 efter registrering.

### Fase 2 – Syntetisk query-generator

Hver sample vælger én tilstand:

| Tilstand | Andel | Formål |
|---|---|---|
| A. `first_person` | 50 % | Ligner de to eksempler: pseudo-3D receiver-boks i perspektiv |
| B. `inspect` | 30 % | Hel eller stor del af Front/Back/Top med moderat perspektiv |
| C. `part_crop` | 20 % | Tæt crop af én informativ del (receiver, handguard, magasin, løb) |

#### A. `first_person` (`fp_render.py`)
- Byg en virtuel 3D-model af **segmenter** (receiver, handguard, løb) som kasser. Hver kasse har en **top-flade** (tekstur fra Top-del, spejlet/orienteret ifølge Fase 0 punkt 6) og en **side-flade** (tekstur fra Back-del). Dimensionerne udledes af del-polygonernes størrelse efter skala-normalisering.
- Med sandsynlighed 0,15 bruges Front-siden i stedet for Back (robusthed for andre viewmodels/inspect-vinkler).
- Virtuelt pinhole-kamera **bag og over våbnet, forskudt mod Back-siden**: yaw 5–40°, pitch 10–45° nedad, roll ±12°, FOV 60–100°. Afstanden fra kamera til receiverens bagende er 0,05–0,6 våbenlængder, så bagenden kan være meget stor (som i `seed_661-ingame`).
- Hver flade projiceres med en homografi (4 hjørner → pinhole) via `cv2.warpPerspective` med alpha. Brug back-face culling og painter's algorithm efter dybde.
- Placér våbnet i en fuld "skærm" (random 16:9, 4:3 eller 1:1, 720–1600 px), typisk nederst til højre, gerne beskåret af billedkanten.
- **Shading pr. flade:** tilfældigt lysretning → Lambert-faktor 0,5–1,2, blødt **spekulært bånd** langs fladen, lysere ved strejfende vinkler, 0–30 % blanding med sløret baggrund (environment-refleksion).
- HUD og okklusion (se nedenfor) lægges på i skærm-koordinater. Derefter croppes med samme logik som inferens-detektoren (bbox omkring det projicerede våben + 0–15 % random margin, klippet ved skærmkanten).

#### B. `inspect` og C. `part_crop`
- Perspektiv-warp (op til 0,25 pr. hjørne), rotation ±25°, skala 0,5–1,3, let elastisk deformation.
- B: 50–100 % af våbnets bbox synlig. C: én informativ del + 0–20 % kontekst.
- Samme shading-model som A, anvendt på hele billedet.

#### Fælles fotometri (alle tilstande)
Global farvetransformation, **altid ens for hele våbnet**:
- Brightness ±30 %, contrast 0,7–1,6, gamma 0,6–1,4, random monoton tone-kurve.
- Saturation-faktor **0,35–1,4** (in-game kan være langt mere afmættet end referencen, jf. 661).
- **Global hue-rotation maks ±15°** og farvetemperatur/tint (inkl. cyan/turkis-stik, jf. 661).
- **Forbudt:** lokale/regionsvise hue-ændringer og hue-rotation > 15°. Assert i kode.
- Blur σ 0–1,8, let motion blur, sensorstøj, nedskalering 15–60 % og op igen, JPEG-kvalitet 30–95, evt. dobbelt komprimering (stream-screenshots).

#### Okklusion og overlays
- **Stickers** (p=0,5 for ≥1, op til 5 stk.): placeres inden for informative dele, 3–15 % af delens areal. Følger fladens perspektiv i tilstand A. Kilde: `data/stickers/` eller procedural (former, tekststreger, gloss; 30 % **holo** = regnbue-gradient der skifter med vinklen).
- **StatTrak-modul** (p=0,3): mørk boks med orange cifre i `stattrak_zone`.
- **Hånd/handske** (p=0,4 i A, 0,15 ellers): organiske former ved handguard/greb. Farver inkl. hudtoner, sort, grøn og **blå** (jf. 661).
- **HUD** (p=0,5 i A, 0,2 ellers): bundpanel (halvtransparent, med tekst som våbennavn og ammo-tal), der gerne overlapper våbnet, scoreboard-boks øverst, crosshair, små tekstlinjer.
- **Slid** (p=0,25): procedural ridse-/kantmaske, hvor teksturen erstattes af sølvgrå metal.
- Random erasing inden for informative dele (p=0,15, maks 10 %).

#### Baggrund
`data/backgrounds/` (random crop) eller procedural (gradienter, støj, slørede farveflader, sløret stenmur/himmel-look). Let kant-bloom.

#### Output
Kvadratisk `input_size` (default 448, deleligt med 14) via **letterbox** (bevar aspect ratio, fyld med neutral grå). Præcis samme letterbox-funktion bruges ved inferens.

**Visuel kontrol:** `scripts/dump_augment_grid.py --n 64 --mode all|first_person|inspect|part_crop`. Vis gridet for `first_person` ved siden af de to eksempler i Fase 3-rapporten.

### Fase 3 – Baseline + træning (STOP og rapportér)

**3a. Zero-shot baseline:** DINOv2 frozen. Galleri = embeddings af syntetiske queries (fx 8 pr. seed fra generatoren, fast RNG-seed). Query klassificeres med nærmeste prototype (cos-sim, max over galleri-poster pr. seed). Evaluér på syntetisk val + real test. Gem i `artifacts/eval/baseline.json`.

**3b. Fine-tuning:**
- Model: DINOv2 → embedding (CLS ⊕ mean-patch) → `Linear(·, 512)` → BatchNorm1d → L2-norm.
- Head: **sub-center ArcFace**, klasser = seeds, `k=4`, s=30, m=0,30.
- Sampling: P=48 seeds × K=2 syntetiske samples pr. step, ny augmentation hver gang (iterationsbaseret).
- Frys patch-embed + de første 6 blokke. Layer-wise LR-decay 0,75. LR head 1e-3, backbone 2e-5, AdamW wd 0,05, cosine, 1000 warmup.
- 40 000 iterationer default, AMP, grad-clip 1,0, checkpoint hver 2000 it.
- Validering hver 2000 it. `best.pt` vælges på **syntetisk first_person top-3**. Real test logges også, men bruges **ikke** til valg (for få billeder → overfitting).
- Lav-ressource-profil i config (ViT-S, input 336, P=32, gradient accumulation). Hvis der ikke er en CUDA-GPU, brug den og sig det.
- Reproducerbarhed: RNG-seeds, config + git-hash pr. run i `artifacts/runs/<timestamp>/`.

Data-loading er CPU-tung: brug `num_workers` = antal kerner − 1, og profilér samples/s. Hvis generatoren er flaskehalsen, så rapportér det, før du optimerer.

**Rapportér:** baseline vs fine-tuned (top-1/3/10, MRR) pr. tilstand og for real test. Medtag augmentation-grid vs eksempler og træningskurver.

### Fase 4 – Query-preprocessing (`io.py`, `detect.py`)
1. Indlæs ud fra **indholdet** (ikke endelsen). EXIF-transpose. Alpha → composite på grå. RGB.
2. Enhver opløsning/aspect ratio accepteres (inden for valideringsgrænserne). Hvis længste side > 4096, nedskaleres først.
3. Grounding DINO tiny `"a rifle."` → højeste box med score > 0,25, udvid 5 %, klip til billedet. Ingen detektion → hele billedet, `auto_crop: false`.
4. Brugerens crop-box fra UI'et **overstyrer altid** auto-detektionen.
5. Letterbox til `input_size` (samme funktion som Fase 2).

Detektoren loades lazy og kan slås fra (`detector.enabled`). Rapportér detektorens hit-rate på real test og på syntetiske first-person-skærme.

### Fase 5 – Evaluering
- **Syntetisk val:** deterministisk (fast RNG-seed), 3 samples pr. seed pr. tilstand, gemt på disk i `artifacts/synthetic_val/`, så de er identiske mellem runs. Brug "hårde" parametre (flere stickers/HUD). Bruges aldrig til træning.
- **Metrikker:** top-1, **top-3 (primær)**, top-10, MRR. Opdelt på tilstand og `has_sticker`.
- **Ablationer** (én tabel i `artifacts/eval/summary.md`): zero-shot vs fine-tuned, med/uden re-ranking, LightGlue vs LoFTR, med/uden flip-TTA, med/uden auto-crop, med/uden first_person-tilstand i træning.
- **Fejlanalyse:** for real-test-fejl gemmes query-crop + top-3 + korrekt seed side om side i `artifacts/eval/failures/`.
- **Mål** (justeres efter baseline): syntetisk first_person top-3 ≥ 90 %, inspect top-3 ≥ 97 %, **begge real-eksempler (555 og 661) i top-3**.

### Fase 6 – Inferens-pipeline (`predict.py`)
1. **Klassifikation:** embed query og (hvis `tta_flip`) den vandret spejlede query. Spejlingen dækker venstrehåndet viewmodel. Logit pr. seed = max over sub-centre, derefter max over TTA-varianter. Tag top `K=20`.
2. **Re-ranking** (`rerank.enabled`):
   - Query-crop skaleres, så længste side ≈ 1024. DISK (maks 2048 kp).
   - Match mod hver kandidats Front-, Back- og Top-reference separat (LightGlue), med homografi pr. view (USAC_MAGSAC, 3 px).
   - Tæl **kun inliers, der ligger i referencens informationsmaske**. `inliers[s] = sum over views`.
   - Referencefeatures: `rerank.cache: precomputed|on_the_fly`. Precomputed = maks 1024 kp pr. reference inden for informationsmasken, fp16, memory-mapped (~0,8 GB i alt). Rapportér faktisk størrelse.
   - `final[s] = z(logit[s]) + β·log1p(inliers[s])`, z standardiseret over de K kandidater. β tunes på syntetisk val (grid 0–2) og gemmes i index-metadata.
3. **Sandsynlighed:** `p = softmax(final / T)` over K. T kalibreres med temperature scaling på syntetisk val. Vises som "relativ sikkerhed".
4. **Usikkerhedsflag:** `low_confidence`, hvis top-1 p < 0,35 eller top-1 logit < kalibreret 5.-percentil for korrekte val-predictions.
5. Returnér top-3 + for hver: matchet view (view med flest inliers, ellers `null`).

**Index** (`chseed-build-index`): `artifacts/index/meta.json` (ckpt-hash, β, T, tærskler, input_size, seed-liste) + evt. `local_features/`. Inferens nægter at starte, hvis index og checkpoint-hash ikke matcher.

**Ydelse:** mål og rapportér tid pr. request (mål: GPU < 1,5 s, CPU < 10 s inkl. re-ranking).

### Fase 7 – Web-API (FastAPI)

```
GET  /                              → static/index.html
GET  /api/health                    → {"status":"ok","model":"<ckpt-hash>","device":"cuda|cpu"}
POST /api/predict                   → multipart/form-data
       file: påkrævet (.jpg/.jpeg/.png)
       crop: valgfri JSON-string {"x","y","w","h"} i originale pixelkoordinater
GET  /api/reference/{view}/{seed}   → PNG fra artifacts/refs/ (transparent baggrund)
```

**Upload-validering (`validation.py`)** – alle krav skal opfyldes:
- Endelse (case-insensitive) ∈ {`.jpg`, `.jpeg`, `.png`} **og** indhold verificeret med Pillow (`format ∈ {"JPEG","PNG"}`). Endelse og indhold behøver ikke matche hinanden indbyrdes (en PNG med endelsen `.jpg` er OK), men begge skal være jpg/png.
- Maks 15 MB, afvist under streaming. Maks 50 megapixel (`Image.MAX_IMAGE_PIXELS` sat eksplicit). Korteste side ≥ 64 px. **Ingen andre krav til størrelse eller aspect ratio.**
- Animeret PNG: kun første frame.
- Fejl: HTTP 400/413/415 med `{"error": "<dansk besked>"}`.
- Uploads gemmes ikke på disk (`web.save_uploads: false`). Ved `true` gemmes de med UUID-navn i `artifacts/uploads/`.

**Respons:**
```json
{
  "results": [
    {"rank": 1, "seed": 661, "probability": 0.72, "matched_view": "top",
     "score": 3.1, "inliers": 214,
     "reference_urls": {"front": "/api/reference/front/661",
                        "back":  "/api/reference/back/661",
                        "top":   "/api/reference/top/661"}},
    {"rank": 2, "...": "..."},
    {"rank": 3, "...": "..."}
  ],
  "crop_used": {"x": 0, "y": 0, "w": 0, "h": 0},
  "auto_crop": true,
  "low_confidence": false,
  "timing_ms": {"detect": 0, "classify": 0, "rerank": 0, "total": 0}
}
```
- Model og index loades én gang ved startup (lifespan). Inferens kører i threadpool med én lock omkring GPU.
- In-memory rate limit pr. IP (10/min, kan slås fra). CORS kun hvis `web.cors_origins` er sat.

### Fase 8 – Frontend (én side, dansk UI)
- Drag-and-drop + filvælger med `accept=".jpg,.jpeg,.png,image/jpeg,image/png"`. Klientside-tjek af type og størrelse med dansk fejlbesked.
- Ved valg af billede: kald `/api/predict` uden crop. Vis billedet i cropperjs med `crop_used` forudfyldt. Knappen "Analysér igen" sender den justerede crop.
- Loading-state.
- 3 resultatkort: rang, seed, relativ sikkerhed i %, og de tre referencebilleder (matchet view fremhævet; Top vises i fuld bredde, da den er en tynd strimmel). Klik på et kort viser query-crop og referencer i stor visning.
- `low_confidence` → gult banner: "Usikkert resultat – prøv et skarpere billede eller beskær tættere om våbnet."
- Vanilla JS, ét CSS-ark, ingen frameworks.

### Fase 9 – Pakning
- `Dockerfile` (python:3.11-slim, CPU-torch). `artifacts/{index,refs,ckpt/best.pt}` mountes som volume. `Learning data/` er **ikke** med i imaget.
- `docker-compose.yml` med port 8000.
- README: installation, Fase 0–9-kommandoer, hvordan man tilføjer real-test-billeder/baggrunde/stickers, og hvordan man starter serveren.

---

## 8. Config (`configs/default.yaml`) – mindst

```yaml
data:
  root: "Learning data/AK-47_Case_Hardened"
  views: [front, back, top]
  parts: configs/parts.yaml
  real_test_dir: data/real_test
  backgrounds_dir: data/backgrounds
  stickers_dir: data/stickers
model:
  backbone: vit_small_patch14_dinov2.lvd142m
  input_size: 448
  embed_dim: 512
  freeze_blocks: 6
loss: {type: subcenter_arcface, s: 30.0, m: 0.30, subcenters: 4}
train:
  iterations: 40000
  P: 48
  K: 2
  lr_backbone: 2.0e-5
  lr_head: 1.0e-3
  layer_decay: 0.75
  weight_decay: 0.05
  warmup: 1000
  amp: true
  seed: 42
augment:
  mode_probs: {first_person: 0.5, inspect: 0.3, part_crop: 0.2}
  first_person:
    yaw_deg: [5, 40]
    pitch_deg: [10, 45]
    roll_deg: [-12, 12]
    fov_deg: [60, 100]
    dist_gunlen: [0.05, 0.6]
    front_side_prob: 0.15
  color:
    hue_max_deg: 15          # hård grænse – assert <= 15
    saturation: [0.35, 1.4]
    contrast: [0.7, 1.6]
    gamma: [0.6, 1.4]
  occlusion:
    sticker_prob: 0.5
    holo_frac: 0.3
    stattrak_prob: 0.3
    hand_prob_fp: 0.4
    hud_prob_fp: 0.5
retrieval:
  k: 20
  tta_flip: true
  rerank: {enabled: true, matcher: lightglue, max_kp_query: 2048, max_kp_ref: 1024, cache: precomputed}
detector: {enabled: true, model: IDEA-Research/grounding-dino-tiny, prompt: "a rifle.", threshold: 0.25}
web: {max_upload_mb: 15, max_megapixels: 50, min_side: 64, save_uploads: false, rate_limit_per_min: 10, conf_threshold: 0.35}
```

---

## 9. Tests (pytest)

- `test_io.py`: billeder med forkert endelse (JPEG-indhold med `.webp`-navn som `seed_555-ingame`) læses korrekt. EXIF-rotation håndteres. RGBA → RGB på grå baggrund.
- `test_validation.py`: accepterer jpg/png i vilkårlige størrelser og aspect ratios (fx 1024×576, 1439×1439, 3840×2160, 300×1200). Afviser `.webp`, `.gif`, webp-indhold omdøbt til `.png`, tekstfil omdøbt til `.jpg`, > 15 MB, decompression bomb og korteste side < 64.
- `test_parts.py`: alle polygoner i `parts.yaml` ligger inden for view-størrelsen og overlapper masken ≥ 90 %.
- `test_augment.py`: output-shape for alle tilstande. Config med `hue_max_deg > 15` fejler. **Farve-invarians:** på et testbillede uden overlays bevarer blå- og guld-klynger inden for masken deres indbyrdes adskillelse (cirkulær hue-forskel mellem klyngecentre ændres < 20°).
- `test_fp_render.py`: projicerede flader ligger inden for skærmen eller er korrekt klippet, og ingen bagflader renderes.
- `test_predict.py`: top-3 er sorteret, sandsynligheder summerer til ≈ 1 over K, og flip-TTA tager max.
- `test_api.py`: `/api/health`, og `/api/predict` med dummy-model (5 seeds) giver korrekt JSON-skema og fejlkoder.
- `test_index_consistency.py`: index nægter at loade ved forkert ckpt-hash.

---

## 10. Arbejdsregler for Claude Code

1. Følg faserne i rækkefølge. **Stop efter Fase 0 og Fase 3** og rapportér kort (tal, billeder, afvigelser).
2. Mål i stedet for at antage. Alt i 3.2 er målt på to seeds og skal verificeres for alle.
3. Antag aldrig en fast størrelse, aspect ratio eller placering af våbnet i brugerens billeder.
4. Hvis Top ↔ Back-orienteringen (Fase 0, punkt 6) er usikker, så spørg brugeren i stedet for at gætte.
5. Hold koden minimal: ingen features eller frameworks ud over spec'en.
6. Kør tests efter hver fase. Alt skal være grønt, før du går videre.
7. Hvis re-ranking eller flip-TTA ikke forbedrer top-3 i ablationen, sæt dem til `false` som default og rapportér det.
8. Real-test-billederne må aldrig bruges til træning eller valg af checkpoint/hyperparametre. Kun til rapportering.

---

## 11. Definition of Done

- [ ] Fase 0-rapport og `parts.yaml` godkendt af brugeren
- [ ] Træning gennemført, `best.pt` og index bygget
- [ ] `artifacts/eval/summary.md` med ablationstabel, hvor seed 555 og 661 begge er i top-3
- [ ] `chseed-serve` kører: upload af jpg/png i vilkårlig størrelse giver top-3 med referencer, og andre filtyper afvises med dansk fejlbesked
- [ ] Alle tests grønne
- [ ] Docker-image bygger og kører på CPU
- [ ] README dækker hele flowet

---

## 12. Senere forbedringer (ikke nu)

- **Ægte 3D-renders:** hvis våbenmodel, UV-map og seed→offset/rotation kan bruges (fx via udtrukne game-assets), kan man rendere rigtige first-person- og inspect-billeder til træning. Det er det største potentielle løft, fordi det erstatter pseudo-3D-composites.
- Fine-tuning på rigtige screenshots, når der er nok til et separat train/val/test-split.
- OCR af HUD-tekst ("Case Hardened") til at afvise billeder af andre skins.

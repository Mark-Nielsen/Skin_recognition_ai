# chseed – AK-47 | Case Hardened seed-genkendelse

Upload et CS2-screenshot af en AK-47 | Case Hardened og få de 3 mest sandsynlige pattern seeds.
Den fulde specifikation står i [SPEC.md](SPEC.md).

> Status: Fase 0 (data-audit og del-annotering) er implementeret. README'en udbygges i Fase 9.

## Installation

Kræver Python 3.11.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Linux/macOS: .venv/bin/python
```

Træningsdata forventes i `Learning data/AK-47_Case_Hardened/{Front,Back,Top}/seed_<N>.webp`
(hentes med `Learning data/Data_scraper.py`). Mappen er read-only for koden.

## Fase 0 – data-audit

```bash
chseed-audit --config configs/default.yaml            # → artifacts/audit/report.md m.m.
python scripts/draft_parts.py --config configs/default.yaml        # (gen)skab draft af configs/parts.yaml
python scripts/draw_parts_overlay.py --config configs/default.yaml # → artifacts/audit/parts_overlay_<view>.png
pytest
```

Real-test-billeder, baggrunde og stickers: se [data/README.md](data/README.md).

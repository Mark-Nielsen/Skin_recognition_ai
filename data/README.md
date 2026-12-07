# data/

Lokale datasæt. Alt her er gitignored undtagen denne fil.

```
data/
├── real_test/          # rigtige screenshots med kendt seed – KUN til evaluering
│   ├── images/
│   └── labels.csv
├── backgrounds/        # valgfri: CS2-map-screenshots uden våben (til compositing)
└── stickers/           # valgfri: PNG-stickers med alpha
```

## Tilføj et real-test-screenshot

1. Læg billedet i `data/real_test/images/`. Formatet læses ud fra indholdet, så filendelsen er ligegyldig.
2. Tilføj en linje til `data/real_test/labels.csv`:

   ```
   filename,item,seed,mode,has_sticker,notes
   mit_billede.png,karambit,123,inspect,0,F-inspect, Back-siden
   ```

   `item` er skin-id'et fra `configs/items.yaml` (fx `ak-47`, `karambit`, `hydra-gloves`).
   `mode` er `first_person`, `inspect` eller `other`. `has_sticker` er `0` eller `1`.

Målet er 50–200 billeder med en blanding af first-person og inspect, med og uden stickers.
Billederne må aldrig bruges til træning eller valg af checkpoint/hyperparametre, kun til rapportering.

## Baggrunde og stickers

- `backgrounds/`: jpg/png-screenshots af maps uden våben i billedet. Er mappen tom, bruges procedurale baggrunde.
- `stickers/`: PNG med transparent baggrund. Er mappen tom, bruges procedurale stickers (inkl. holo).

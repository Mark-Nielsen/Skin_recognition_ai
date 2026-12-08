"""Henter referencebilleder af alle Case Hardened-skins i CS2 fra dispattern.

Kilde: https://disfile.dispattern.com/<KATEGORI>/<VÅBEN>/<SKIN>/<View>/<seed>.webp
(robots.txt på disfile tillader crawling af renders; kun /api/ er udelukket).

Case Hardened findes på 24 genstande i CS2 (20 knive, Hydra-handsker, AK-47, Five-SeveN,
MAC-10), og dispattern har dem alle. M9 Bayonet og Shadow Daggers står ikke i sitemap.xml, men
ligger på billedværten under mapper med mellemrum ("M9 BAYONET", "SHADOW DAGGERS").

Output (relativt til denne fil):
    <Navn>_Case_Hardened/<View>/seed_<N>.webp     fx Karambit_Case_Hardened/Front/seed_661.webp
    manifest.json                                 hvad der er hentet, antal og fejl

Brug:
    python Data_scraper.py                 # hent alt (springer eksisterende filer over)
    python Data_scraper.py --only Karambit AK-47
    python Data_scraper.py --list          # vis skins og stier
    python Data_scraper.py --check         # tjek kun hvilke views der findes (seed 0)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://disfile.dispattern.com"
USER_AGENT = "chseed-dataset-scraper/2.0 (+research; polite, resumable)"
SEEDS = range(1001)                    # pattern seeds 0–1000 (seed 1001 findes ikke)
OUT_DIR = Path(__file__).resolve().parent
RETRIES = 5
TIMEOUT = 30


@dataclass(frozen=True)
class Skin:
    name: str          # visningsnavn i CS2
    category: str      # dispattern-kategori (bemærk stavemåden KNIFES)
    folder: str        # våbenmappe
    skin: str          # skinmappe
    views: tuple[str, ...]

    @property
    def out_name(self) -> str:
        return self.name.replace(" ", "_") + "_Case_Hardened"

    def url(self, view: str, seed: int) -> str:
        folder = urllib.parse.quote(self.folder)  # fx "M9 BAYONET" → "M9%20BAYONET"
        return f"{BASE_URL}/{self.category}/{folder}/{self.skin}/{view}/{seed}.webp"


V3 = ("Front", "Back", "Top")
SKINS: list[Skin] = [
    # Våben
    Skin("AK-47", "WEAPONS", "AK-47", "AK-47_CASE_HARDENED", V3),
    Skin("Five-SeveN", "WEAPONS", "FIVE-SEVEN", "FIVE-SEVEN_CASE_HARDENED", V3),
    Skin("MAC-10", "WEAPONS", "MAC-10", "MAC-10_CASE_HARDENED", V3),
    # Handsker (kun Front/Back)
    Skin("Hydra Gloves", "GLOVES", "HYDRA", "HYDRA_GLOVES_CASE_HARDENED", ("Front", "Back")),
    # Knive
    Skin("Bayonet", "KNIFES", "BAYONET", "BAYONET_CASE_HARDENED", V3),
    Skin("Bowie Knife", "KNIFES", "BOWIE", "BOWIE_KNIFE_CASE_HARDENED", V3),
    Skin("Butterfly Knife", "KNIFES", "BUTTERFLY", "BUTTERFLY_KNIFE_CASE_HARDENED", V3),
    Skin("Classic Knife", "KNIFES", "CLASSIC", "CLASSIC_KNIFE_CASE_HARDENED", V3),
    Skin("Falchion Knife", "KNIFES", "FALCHION", "FALCHION_KNIFE_CASE_HARDENED", V3),
    Skin("Flip Knife", "KNIFES", "FLIP", "FLIP_KNIFE_CASE_HARDENED", V3),
    Skin("Gut Knife", "KNIFES", "GUT", "GUT_KNIFE_CASE_HARDENED", V3),
    Skin("Huntsman Knife", "KNIFES", "HUNTSMAN", "HUNTSMAN_KNIFE_CASE_HARDENED", V3),
    Skin("Karambit", "KNIFES", "KARAMBIT", "KARAMBIT_CASE_HARDENED", V3),
    Skin("Kukri Knife", "KNIFES", "KUKRI", "KUKRI_KNIFE_CASE_HARDENED", V3),
    Skin("Navaja Knife", "KNIFES", "NAVAJA", "NAVAJA_KNIFE_CASE_HARDENED", V3),
    Skin("Nomad Knife", "KNIFES", "NOMAD", "NOMAD_KNIFE_CASE_HARDENED", V3),
    Skin("Paracord Knife", "KNIFES", "PARACORD", "PARACORD_KNIFE_CASE_HARDENED", V3),
    Skin("Skeleton Knife", "KNIFES", "SKELETON", "SKELETON_KNIFE_CASE_HARDENED", V3),
    Skin("Stiletto Knife", "KNIFES", "STILETTO", "STILETTO_KNIFE_CASE_HARDENED", V3),
    Skin("Survival Knife", "KNIFES", "SURVIVAL", "SURVIVAL_KNIFE_CASE_HARDENED", V3),
    Skin("Talon Knife", "KNIFES", "TALON", "TALON_KNIFE_CASE_HARDENED", V3),
    Skin("Ursus Knife", "KNIFES", "URSUS", "URSUS_KNIFE_CASE_HARDENED", V3),
    Skin("M9 Bayonet", "KNIFES", "M9 BAYONET", "M9_BAYONET_CASE_HARDENED", V3),
    Skin("Shadow Daggers", "KNIFES", "SHADOW DAGGERS", "SHADOW_DAGGERS_CASE_HARDENED", V3),
]


def _request(url: str, method: str = "GET") -> tuple[int, bytes, str]:
    req = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.status, (r.read() if method == "GET" else b""), r.headers.get("Content-Type", "")


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def png_to_webp(data: bytes) -> bytes | None:
    """Konvertér PNG til tabsfri WebP (kræver Pillow; ellers None)."""
    try:
        import io

        from PIL import Image
    except ImportError:
        return None
    buf = io.BytesIO()
    Image.open(io.BytesIO(data)).save(buf, "WEBP", lossless=True)
    return buf.getvalue()


def exists(url: str) -> bool:
    try:
        return _request(url, "HEAD")[0] == 200
    except Exception:
        return False


def download(skin: Skin, view: str, seed: int) -> str:
    path = OUT_DIR / skin.out_name / view / f"seed_{seed}.webp"
    if path.exists() and path.stat().st_size > 0:
        return "skipped"
    url = skin.url(view, seed)
    for attempt in range(RETRIES):
        try:
            status, data, ctype = _request(url)
            if data[:8] == PNG_MAGIC:  # enkelte filer leveres som PNG trods .webp-navnet
                data = png_to_webp(data)
                if data is None:
                    return f"PNG i stedet for WebP (installér Pillow for at konvertere): {url}"
            if "image/" not in ctype or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
                return f"ugyldigt indhold ({ctype}): {url}"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, path)  # atomisk: aldrig halve filer
            return "downloaded"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return f"404: {url}"
            if e.code not in (429, 500, 502, 503, 504):
                return f"HTTP {e.code}: {url}"
        except Exception:  # netværksfejl → prøv igen
            pass
        time.sleep(min(60, 2 ** attempt + random.random()))
    return f"opgav efter {RETRIES} forsøg: {url}"


def check() -> None:
    for s in SKINS:
        found = [v for v in ("Front", "Back", "Top", "Left", "Right") if exists(s.url(v, 0))]
        flag = "" if tuple(found) == s.views else f"  <-- forventede {s.views}"
        print(f"{s.name:16s} {s.category}/{s.folder}/{s.skin}: {found}{flag}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Hent Case Hardened-referencer fra dispattern")
    ap.add_argument("--only", nargs="+", help="kun disse skins (visningsnavn, fx Karambit AK-47)")
    ap.add_argument("--workers", type=int, default=6, help="samtidige downloads (vær høflig)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.list:
        for s in SKINS:
            print(f"{s.name:16s} -> {s.out_name:32s} {s.category}/{s.folder}/{s.skin} {s.views}")
        return
    if args.check:
        check()
        return

    skins = SKINS
    if args.only:
        wanted = {n.lower() for n in args.only}
        skins = [s for s in SKINS if s.name.lower() in wanted]
        if not skins:
            sys.exit(f"Ingen skins matcher {args.only}. Brug --list.")

    tasks = [(s, v, seed) for s in skins for v in s.views for seed in SEEDS]
    print(f"Henter {len(tasks)} billeder ({len(skins)} skins) til {OUT_DIR} med {args.workers} workers")
    stats = {s.name: {"downloaded": 0, "skipped": 0, "errors": []} for s in skins}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(download, *t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            s, v, seed = futures[fut]
            res = fut.result()
            st = stats[s.name]
            if res in ("downloaded", "skipped"):
                st[res] += 1
            else:
                st["errors"].append(res)
            if i % 1000 == 0 or i == len(tasks):
                rate = i / (time.time() - t0)
                eta = (len(tasks) - i) / max(rate, 1e-9) / 60
                print(f"  {i}/{len(tasks)}  ({rate:.1f}/s, ca. {eta:.0f} min tilbage)", flush=True)

    manifest_p = OUT_DIR / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    for s in skins:
        d = OUT_DIR / s.out_name
        counts = {v: len(list((d / v).glob("seed_*.webp"))) if (d / v).is_dir() else 0 for v in s.views}
        manifest[s.out_name] = {"name": f"{s.name} | Case Hardened", "source": f"{BASE_URL}/{s.category}/{urllib.parse.quote(s.folder)}/{s.skin}",
                                "views": list(s.views), "files_per_view": counts,
                                "complete": all(c == len(SEEDS) for c in counts.values()),
                                "errors": stats[s.name]["errors"][:20]}
    manifest.pop("_not_available_on_dispattern", None)
    manifest_p.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\nFærdig på {(time.time() - t0) / 60:.1f} min.")
    for s in skins:
        st = stats[s.name]
        print(f"  {s.name:16s} hentet {st['downloaded']:5d}  sprunget over {st['skipped']:5d}  fejl {len(st['errors'])}")
    n_err = sum(len(st["errors"]) for st in stats.values())
    if n_err:
        print(f"{n_err} fejl – kør scriptet igen for at hente det manglende. Se manifest.json.")


if __name__ == "__main__":
    main()

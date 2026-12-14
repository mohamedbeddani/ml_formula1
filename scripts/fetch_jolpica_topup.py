"""Fetch from the live Jolpica-F1 API every completed round of the latest season that is newer
than the database dump. Raw JSON pages are stored unchanged under raw/jolpica_api/."""
import json
import os
import sys
import time

import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "raw", "jolpica_api")
os.makedirs(OUT, exist_ok=True)
BASE = "https://api.jolpi.ca/ergast/f1/"
S = requests.Session()


def get_all(path, key):
    """Paginate an endpoint; returns list of all Races entries merged page by page (raw pages saved)."""
    pages, offset, limit = [], 0, 100
    while True:
        fn = os.path.join(OUT, path.strip("/").replace("/", "_") + f"_o{offset}.json")
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as f:
                js = json.load(f)
        else:
            for attempt in range(8):
                r = S.get(BASE + path, params={"limit": limit, "offset": offset}, timeout=60)
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(10 * (attempt + 1))
                    continue
                r.raise_for_status()
                js = r.json()
                break
            else:
                raise RuntimeError("failed " + path)
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(js, f)
            time.sleep(0.5)
        pages.append(js)
        total = int(js["MRData"]["total"])
        offset += limit
        if offset >= total:
            return pages


if __name__ == "__main__":
    year = int(sys.argv[1])
    rounds = [int(x) for x in sys.argv[2:]]
    for rnd in rounds:
        for ep, key in [("results", "RaceTable"), ("qualifying", "RaceTable"), ("sprint", "RaceTable"),
                        ("laps", "RaceTable"), ("pitstops", "RaceTable"),
                        ("driverstandings", "StandingsTable"), ("constructorstandings", "StandingsTable")]:
            p = get_all(f"{year}/{rnd}/{ep}/", key)
            print(year, rnd, ep, "pages", len(p), "total", p[0]["MRData"]["total"], flush=True)

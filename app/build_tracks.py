"""Adds the car position (x, y) to every replay file and draws each circuit outline from telemetry.
python app/build_tracks.py   (~2-3 min). Needs app/data/replay/ from precompute.py."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
TELE = ROOT / "processed" / "clean"


def outline(t):
    """One clean lap of the driver with most data, x/y sampled to ~250 points (the circuit shape)."""
    drv = t.driver.value_counts().index[0]
    d = t[t.driver == drv]
    laps = d[d.lap.between(2, 8)].groupby("lap").size()
    lap = laps.idxmax()
    g = d[d.lap == lap].sort_values("session_time")
    step = max(1, len(g) // 250)
    return [[round(float(x)), round(float(y))] for x, y in zip(g.x.to_numpy()[::step], g.y.to_numpy()[::step])]


tracks = {}
for f in sorted((DATA / "replay").glob("*/*.parquet")):
    year = f.parent.name
    t = pd.read_parquet(TELE / year / f.name, columns=["driver", "session_time", "x", "y", "lap"])
    t = t.dropna(subset=["session_time", "x", "y"])
    t["sec"] = t.session_time.round().astype("int64")
    xy = t.groupby(["driver", "sec"], sort=False)[["x", "y"]].mean().reset_index()
    r = pd.read_parquet(f)
    if "x" in r.columns:
        r = r.drop(columns=["x", "y"])
    r["sec"] = r.session_time.round().astype("int64")
    r = r.merge(xy, on=["driver", "sec"], how="left").drop(columns="sec")
    r[["x", "y"]] = r[["x", "y"]].astype("float32")
    r.to_parquet(f, index=False)
    tracks[f"{year}|{f.stem}"] = outline(t)
    print(year, f.stem, f"x,y found for {r.x.notna().mean():.0%} of seconds", flush=True)

(DATA / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
print("written", DATA / "tracks.json", len(tracks), "circuits")

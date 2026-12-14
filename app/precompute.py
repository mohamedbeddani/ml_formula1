"""Prepares everything the app needs, once (python app/precompute.py, ~10 min).

1. Alarm thresholds: the tuned model scores the full 2024 season (validation). The riskiest 5 %, 1 % and
   0.1 % of car-seconds define the yellow / orange / red alarm levels (the same budgets as the report).
2. Replay: every 2025-2026 race (never seen in training or tuning) scored second by second, per driver,
   with the real incidents (onset time, level, type, race-control message).
3. Examples: a 'typical' second and real seconds just before incidents, used by "Try it yourself",
   and a CSV example for the upload page.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_lib as HY  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
MODEL = joblib.load(ROOT / "models" / "hparam_search" / "crash_risk_tuned.joblib")
FEATS = MODEL["features"]
KEEP = ["driver", "session_time", "lap", "speed", "y_5s", "seconds_to_event", "event_level"]


def score(d):
    return MODEL["model"].predict_proba(d[FEATS].fillna(-999))[:, 1]


def thresholds():
    scores, normal_rows = [], []
    rng = np.random.default_rng(0)
    for f in sorted((HY.FEAT / "2024").glob("*.parquet")):
        d = HY.load_race(f)
        scores.append(score(d).astype("float32"))
        normal_rows.append(d[d.y_10s == 0].sample(frac=0.02, random_state=int(rng.integers(1e9)))[FEATS])
    s = np.concatenate(scores)
    typical = pd.concat(normal_rows).median()
    out = {"median": float(np.median(s)), "yellow": float(np.quantile(s, 0.95)),
           "orange": float(np.quantile(s, 0.99)), "red": float(np.quantile(s, 0.999)), "seconds": int(len(s))}
    return out, typical


def incidents_of(year, race, d):
    """Real incidents of the race: onset = the moment labels start counting down (seconds_to_event)."""
    ev = pd.read_parquet(ROOT / "processed" / "events.parquet")
    ev = ev[(ev.year == year) & (ev.race == race)]
    pos = d[d.y_10s == 1]
    out = []
    for drv, g in pos.groupby("driver"):
        onset = float((g.session_time + g.seconds_to_event).round(0).mode().iloc[0])
        lap = int(g.lap.iloc[-1])
        e = ev[(ev.driver == drv) & (ev.lap.between(lap - 1, lap + 1))]
        e = e.sort_values("level", ascending=False).head(1)
        out.append({"driver": drv, "t": onset, "lap": lap, "level": int(g.event_level.max()),
                    "type": e.type.iloc[0] if len(e) else "incident",
                    "message": e.message.iloc[0] if len(e) else ""})
    return out


def main():
    DATA.mkdir(exist_ok=True)
    thr, typical = thresholds()
    print("thresholds (2024):", thr)

    races, examples = [], []
    for year in [2025, 2026]:
        (DATA / "replay" / str(year)).mkdir(parents=True, exist_ok=True)
        for f in sorted((HY.FEAT / str(year)).glob("*.parquet")):
            d = HY.load_race(f)
            d["risk"] = score(d)
            d[KEEP + ["risk"]].to_parquet(DATA / "replay" / str(year) / f.name, index=False)
            inc = incidents_of(year, f.stem, d)
            races.append({"year": year, "race": f.stem, "drivers": sorted(d.driver.unique().tolist()),
                          "incidents": inc})
            # real seconds 1-2 s before an incident (for "Try it yourself" and the CSV example)
            for i in inc:
                pre = d[(d.driver == i["driver"]) & (d.y_5s == 1)]
                if len(pre):
                    r = pre.iloc[-2] if len(pre) > 1 else pre.iloc[-1]
                    examples.append({"label": f"{year} {f.stem}: {i['driver']}, lap {i['lap']} ({i['type']})",
                                     "risk": float(r.risk), "features": {c: (None if pd.isna(r[c]) else float(r[c])) for c in FEATS}})
            print(f"{year} {f.stem}: {len(d):,} seconds, {len(inc)} incidents", flush=True)

    # CSV example: the last 60 s before the riskiest-scored incident, + 60 s after for context
    best = max(examples, key=lambda e: e["risk"])
    year, race = int(best["label"][:4]), best["label"][5:].split(":")[0]
    drv = best["label"].split(": ")[1].split(",")[0]
    d = HY.load_race(HY.FEAT / str(year) / f"{race}.parquet")
    g = d[d.driver == drv]
    t_end = g[g.y_5s == 1].session_time.max()
    g = g[g.session_time.between(t_end - 90, t_end)]
    g[["driver", "lap", "session_time"] + FEATS].to_csv(DATA / "example_upload.csv", index=False)

    examples.sort(key=lambda e: -e["risk"])
    meta = {"thresholds": thr, "features": FEATS, "settings": MODEL["settings"],
            "typical": {c: (None if pd.isna(v) else float(v)) for c, v in typical.items()},
            "examples": examples[:12], "races": races}
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("written", DATA / "meta.json")


if __name__ == "__main__":
    main()

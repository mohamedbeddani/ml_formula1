"""F1 Incident Risk - web app (condition 5: deploy the best model, predict on new samples).

Run:   python app/server.py      then open http://localhost:8000
Model: the tuned hybrid Random Forest (notebook 11), 47 features.
Before the first run: python app/precompute.py (replay data, alarm thresholds, examples).
"""
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file, send_from_directory

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
import features_meta as FM  # noqa: E402
DATA = APP / "data"
MODEL = joblib.load(ROOT / "models" / "hparam_search" / "crash_risk_tuned.joblib")
FEATS = MODEL["features"]
META = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
THR = META["thresholds"]
TYPICAL = META["typical"]
MAX_ROWS = 200_000
INSIGHTS = (DATA / "insights.json").read_text(encoding="utf-8")      # built by build_insights.py
TRACKS = json.loads((DATA / "tracks.json").read_text(encoding="utf-8"))   # built by build_tracks.py

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024


def score(X):
    return MODEL["model"].predict_proba(X[FEATS].astype("float32").fillna(-999))[:, 1]


def level(r):
    """Alarm levels = share of 2024 car-seconds that are riskier (validation season)."""
    return np.select([r >= THR["red"], r >= THR["orange"], r >= THR["yellow"]], ["red", "orange", "yellow"], "green")


def complete(df):
    """Missing feature columns are filled with the typical 2024 value; returns the names filled."""
    missing = [c for c in FEATS if c not in df.columns]
    for c in missing:
        df[c] = np.nan if TYPICAL[c] is None else TYPICAL[c]
    return missing


@app.get("/")
def index():
    return send_from_directory(APP / "static", "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(APP / "static", name, max_age=0)


@app.get("/api/meta")
def meta():
    return jsonify({k: META[k] for k in ["thresholds", "features", "settings", "typical", "examples"]} |
                   {"races": [{k: r[k] for k in ["year", "race", "drivers", "incidents"]} for r in META["races"]]})


@app.get("/api/replay")
def replay():
    year, race, driver = request.args.get("year", ""), request.args.get("race", ""), request.args.get("driver", "")
    known = {(str(r["year"]), r["race"]) for r in META["races"]}
    if (year, race) not in known:                       # only files we wrote ourselves can be opened
        return jsonify({"error": "unknown race"}), 404
    d = pd.read_parquet(DATA / "replay" / year / f"{race}.parquet")
    g = d[d.driver == driver].sort_values("session_time")
    if g.empty:
        return jsonify({"error": "unknown driver"}), 404
    t0 = float(d.session_time.min())
    return jsonify({"t": ((g.session_time - t0) / 60).round(3).tolist(), "lap": g.lap.astype(int).tolist(),
                    "speed": g.speed.round(0).fillna(0).tolist(), "risk": g.risk.round(5).tolist(),
                    "t0": t0, "alarms": {lv: int((level(g.risk.to_numpy()) == lv).sum()) for lv in ["yellow", "orange", "red"]}})


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    row = {c: TYPICAL[c] for c in FEATS}
    for c, v in body.items():
        if c in row:
            try:
                row[c] = None if v is None else float(v)
            except (TypeError, ValueError):
                return jsonify({"error": f"{c} must be a number"}), 400
    r = float(score(pd.DataFrame([row], dtype="float64"))[0])
    return jsonify({"risk": r, "level": str(level(np.array([r]))[0]), "times_typical": r / THR["median"]})


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "no file"}), 400
    try:
        df = pd.read_csv(io.BytesIO(f.read()), nrows=MAX_ROWS + 1)
    except Exception as e:  # noqa: BLE001 - any parse error goes back to the user
        return jsonify({"error": f"could not read the CSV: {e}"}), 400
    if len(df) > MAX_ROWS:
        return jsonify({"error": f"too many rows (max {MAX_ROWS:,})"}), 400
    if not any(c in df.columns for c in FEATS):
        return jsonify({"error": "none of the 47 model columns were found (see the example CSV)"}), 400
    for c in FEATS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    filled = complete(df)
    r = score(df)
    lv = level(r)
    out = pd.DataFrame({"row": np.arange(1, len(df) + 1), "risk": r.round(5), "level": lv})
    for c in ["driver", "lap", "session_time"]:
        if c in df.columns:
            out[c] = df[c].astype(str)
    return jsonify({"rows": out.to_dict("records"), "filled": filled,
                    "summary": {k: int((lv == k).sum()) for k in ["green", "yellow", "orange", "red"]}})


@app.get("/api/insights")
def insights():
    return app.response_class(INSIGHTS, mimetype="application/json")


def _ints(a, k):
    """NaN-safe list of ints (value * k) for compact JSON."""
    a = np.asarray(a, dtype="float64") * k
    return [None if np.isnan(v) else int(round(v)) for v in a]


@app.get("/api/race")
def race():
    """All drivers of a race on a shared 2-second grid: risk, x, y (race mode and track map)."""
    year, name = request.args.get("year", ""), request.args.get("race", "")
    meta = next((r for r in META["races"] if str(r["year"]) == year and r["race"] == name), None)
    if meta is None:
        return jsonify({"error": "unknown race"}), 404
    d = pd.read_parquet(DATA / "replay" / year / f"{name}.parquet")
    t0 = float(d.session_time.min())
    d["bin"] = ((d.session_time - t0) // 2).astype("int64")
    g = d.groupby(["bin", "driver"]).last()
    grid = np.arange(0, int(d.bin.max()) + 1)
    risk, xs, ys = (g[c].unstack("driver").reindex(grid) for c in ("risk", "x", "y"))
    lap = d.groupby("bin").lap.max().reindex(grid).ffill().fillna(1).astype(int)
    return jsonify({"t0": t0, "step": 2, "lap": lap.tolist(), "track": TRACKS.get(f"{year}|{name}", []),
                    "drivers": {c: {"risk": _ints(risk[c], 1000), "x": _ints(xs[c], 1), "y": _ints(ys[c], 1)}
                                for c in risk.columns},
                    "incidents": meta["incidents"]})


@app.post("/api/explain")
def explain():
    """'Why this risk?': replace one group of features at a time by the typical value and see how much
    the score drops. Positive = this group pushes the risk up. Approximate (groups interact)."""
    body = request.get_json(silent=True) or {}
    row = {c: TYPICAL[c] for c in FEATS}
    for c, v in body.items():
        if c in row:
            try:
                row[c] = None if v is None else float(v)
            except (TypeError, ValueError):
                return jsonify({"error": f"{c} must be a number"}), 400
    rows, names = [row], ["actual"]
    for g, feats in FM.GROUPS.items():
        r = dict(row)
        for f in feats:
            r[f] = TYPICAL[f]
        rows.append(r)
        names.append(g)
    s = score(pd.DataFrame(rows, dtype="float64"))
    base = float(s[0])
    out = [{"group": g, "effect": base - float(v), "features": FM.GROUPS[g]} for g, v in zip(names[1:], s[1:])]
    out.sort(key=lambda o: -abs(o["effect"]))
    return jsonify({"risk": base, "typical_risk": THR["median"], "groups": out})


@app.get("/api/example.csv")
def example():
    return send_file(DATA / "example_upload.csv", as_attachment=True, download_name="example_upload.csv")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)

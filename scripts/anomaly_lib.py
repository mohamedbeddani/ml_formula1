"""Normal-driving model + anomaly scores (the user's idea: learn each driver's normal range under the
current conditions, then flag seconds outside that range).

Layer 1 - normal model: Gradient Boosting QUANTILE regression predicts, for every second, the
          10th / 50th / 90th percentile of the car's speed given: the driver's usual speed at this
          point of the lap (previous laps), weather, tyres, race phase, gap to the car ahead, ...
          -> the normal range [p10, p90] under these conditions.
          Trained on NORMAL seconds only (not the 10 s before an incident), 2018-2023, one model
          per season (memory: ~1 GB free RAM) -> all the data is used, piece by piece.
Layer 2 - anomaly scores: how far the real speed is outside the normal range, and over the last
          10 seconds.
Leakage rules: a 2018-2023 race is scored with the models of the OTHER seasons only (season
rotation); 2024-2026 races with all six models. Every input is known at that moment.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "processed" / "features"
ANOM = ROOT / "processed" / "anomaly"
MODELS = ROOT / "models" / "normal_speed"
TRAIN_YEARS = list(range(2018, 2024))
QUANTILES = (0.1, 0.5, 0.9)
TYRES = {"SOFT": "soft", "SUPERSOFT": "soft", "ULTRASOFT": "soft", "HYPERSOFT": "soft", "MEDIUM": "medium",
         "HARD": "hard", "SUPERHARD": "hard", "INTERMEDIATE": "inter", "WET": "wet"}
CONTEXT = ["usual_speed", "rel_distance", "lap", "tyre_age_laps", "rainfall", "track_temp", "air_temp", "humidity",
           "wind_speed", "dist_ahead", "position_prev_lap", "is_out_lap", "drs",
           "tyre_soft", "tyre_medium", "tyre_hard", "tyre_inter", "tyre_wet"]
KEEP = ["year", "race", "driver", "session_time", "lap", "speed", "seconds_to_event", "event_level", "y_5s", "y_10s"]


def load_context(f, normal_only=False):
    one_hot = {"tyre_soft", "tyre_medium", "tyre_hard", "tyre_inter", "tyre_wet"}   # built below from `compound`
    cols = list(dict.fromkeys(KEEP + [c for c in CONTEXT if c not in one_hot] + ["compound"]))
    d = pd.read_parquet(f, columns=cols)
    if normal_only:
        d = d[d.y_10s == 0]
    grp = d.pop("compound").map(TYRES)
    for t in ["soft", "medium", "hard", "inter", "wet"]:
        d[f"tyre_{t}"] = (grp == t).astype("float32")
    for c in CONTEXT:
        d[c] = d[c].astype("float32")
    d["speed"] = d["speed"].astype("float32")
    return d


def train_season(year, max_iter=200):
    """Three quantile models (p10, p50, p90) for one season of normal driving."""
    d = pd.concat([load_context(f, normal_only=True) for f in sorted((FEAT / str(year)).glob("*.parquet"))],
                  ignore_index=True)
    X, y = d[CONTEXT], d["speed"]
    MODELS.mkdir(parents=True, exist_ok=True)
    for q in QUANTILES:
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=max_iter, learning_rate=0.1,
                                          max_leaf_nodes=63, min_samples_leaf=200, random_state=0)
        m.fit(X, y)
        joblib.dump(m, MODELS / f"{year}_q{int(q * 100)}.joblib")
    return len(d)


def load_models():
    return {(y, q): joblib.load(MODELS / f"{y}_q{int(q * 100)}.joblib") for y in TRAIN_YEARS for q in QUANTILES}


def predict_range(d, models, race_year):
    """Average of the season models, leaving out the race's own season (season rotation)."""
    use = [y for y in TRAIN_YEARS if y != race_year]
    X = d[CONTEXT]
    out = {}
    for q in QUANTILES:
        out[q] = np.mean([models[(y, q)].predict(X) for y in use], axis=0)
    p10, p50, p90 = np.minimum(out[0.1], out[0.5]), out[0.5], np.maximum(out[0.9], out[0.5])
    return p10, p50, p90


def anomaly_scores(d, p10, p50, p90):
    d = d.copy()
    d["normal_low"], d["normal_mid"], d["normal_high"] = p10, p50, p90
    width = np.maximum(p90 - p10, 1.0)
    d["normal_width"] = p90 - p10
    d["z"] = (d.speed - p50) / width                                 # 0 = typical, +/- = faster/slower
    d["above"] = np.maximum(d.speed - p90, 0) / width                # faster than the normal range
    d["below"] = np.maximum(p10 - d.speed, 0) / width                # slower than the normal range
    d["outside"] = ((d.speed > p90) | (d.speed < p10)).astype("float32")
    d = d.sort_values(["driver", "session_time"])
    g = d.groupby("driver", sort=False)
    roll = lambda c, how: g[c].transform(lambda s: getattr(s.rolling(10, min_periods=3), how)())
    d["above_max_10s"] = roll("above", "max")
    d["below_max_10s"] = roll("below", "max")
    d["abs_z_mean_10s"] = g["z"].transform(lambda s: s.abs().rolling(10, min_periods=3).mean())
    d["outside_frac_10s"] = roll("outside", "mean")
    return d


def score_race(f, models):
    year = int(f.parent.name)
    d = load_context(f)
    p10, p50, p90 = predict_range(d, models, year)
    d = anomaly_scores(d, p10, p50, p90)
    out = ANOM / str(year) / f.name
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = KEEP + ["normal_low", "normal_mid", "normal_high", "normal_width", "z", "above", "below", "outside",
                   "above_max_10s", "below_max_10s", "abs_z_mean_10s", "outside_frac_10s"]
    d[cols].to_parquet(out, index=False, compression="zstd")
    return len(d)

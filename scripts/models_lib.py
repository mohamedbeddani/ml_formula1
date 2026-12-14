"""Stage 5 - MODELS: data loading, metrics and evaluation helpers for the crash-risk model."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "processed" / "features"

TRAIN_YEARS = range(2018, 2024)    # learn from the past
VAL_YEARS = [2024]                 # choose the model
TEST_YEARS = [2025, 2026]          # final exam, used once

NUMERIC = ["speed", "speed_mean_10s", "speed_min_10s", "speed_max_10s", "speed_std_10s", "speed_change_2s",
           "speed_change_10s", "throttle_mean_10s", "throttle_std_10s", "brake_frac_10s",
           "throttle_brake_overlap_10s", "rpm_mean_10s", "gear", "gear_changes_10s", "acc_x_min_10s",
           "acc_x_max_10s", "acc_y_absmax_10s", "acc_y_std_10s", "acc_z_std_10s", "dist_ahead",
           "dist_ahead_min_10s", "drs", "lap", "rel_distance", "is_out_lap", "tyre_age_laps", "position_prev_lap",
           "air_temp", "track_temp", "humidity", "rainfall", "wind_speed", "speed_deficit",
           "speed_deficit_max_10s"]
TYRES = {"SOFT": "soft", "SUPERSOFT": "soft", "ULTRASOFT": "soft", "HYPERSOFT": "soft", "MEDIUM": "medium",
         "HARD": "hard", "SUPERHARD": "hard", "INTERMEDIATE": "inter", "WET": "wet"}
TYRE_COLS = [f"tyre_{t}" for t in ["soft", "medium", "hard", "inter", "wet"]]
FEATURES = NUMERIC + TYRE_COLS
ID_COLS = ["year", "race", "driver", "session_time", "seconds_to_event", "event_level"]


def prepare(df):
    """tyre compound -> 5 yes/no columns (2018 names grouped: hyper/ultra/super-soft = soft)."""
    grp = df["compound"].map(TYRES)
    for t in ["soft", "medium", "hard", "inter", "wet"]:
        df[f"tyre_{t}"] = (grp == t).astype("float32")
    for c in NUMERIC:
        df[c] = df[c].astype("float32")
    return df.drop(columns=["compound"])


def load(years, target="y_5s", neg_frac=None, seed=0):
    """Load feature files of the given seasons. neg_frac < 1 keeps all positive rows and only a random
    fraction of the negative rows (undersampling) - used for training only."""
    cols = ID_COLS + NUMERIC + ["compound", "y_5s", "y_10s"]
    rng = np.random.default_rng(seed)
    parts = []
    for y in years:
        for f in sorted((FEAT / str(y)).glob("*.parquet")):
            d = pd.read_parquet(f, columns=cols)
            if neg_frac is not None:
                d = d[(d[target] == 1) | (rng.random(len(d)) < neg_frac)]
            parts.append(prepare(d))
    return pd.concat(parts, ignore_index=True)


def event_ids(df):
    """Every positive row belongs to one incident: (race, driver, onset time)."""
    onset = (df["session_time"] + df["seconds_to_event"]).round(2)
    return df["year"].astype(str) + "|" + df["race"].astype(str) + "|" + df["driver"].astype(str) + "|" + onset.astype(str)


def evaluate(y, score, df, target="y_5s", budgets=(0.001, 0.005, 0.01, 0.05)):
    """Row metrics (PR-AUC, ROC-AUC) + what happens if we raise an alarm on the riskiest X % of
    car-seconds: precision, lift over chance, and how many INCIDENTS get at least one alarm before
    they start (incident recall)."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    base = y.mean()
    res = {"PR-AUC": average_precision_score(y, score), "ROC-AUC": roc_auc_score(y, score),
           "PR-AUC / chance": average_precision_score(y, score) / base}
    pos = y == 1
    ev = event_ids(df[pos])
    for b in budgets:
        thr = np.quantile(score, 1 - b)
        alarm = score >= thr
        prec = y[alarm].mean() if alarm.any() else 0.0
        caught = pd.Series(alarm[pos]).groupby(ev.values).any()
        res[f"top {b:.1%}: precision"] = prec
        res[f"top {b:.1%}: lift"] = prec / base
        res[f"top {b:.1%}: incidents caught"] = caught.mean()
    return res

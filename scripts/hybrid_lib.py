"""Hybrid crash-risk model: the old features + the anomaly scores of the normal-driving model,
compared with the old model on exactly the same data, with season rotation (cross-validation)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import models_lib as M

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "processed" / "features"
ANOM = ROOT / "processed" / "anomaly"
SEASONS = list(range(2018, 2027))
ANOMALY_FEATURES = ["z", "above", "below", "above_max_10s", "below_max_10s", "abs_z_mean_10s",
                    "outside_frac_10s", "normal_width"]
OLD = M.FEATURES                       # 39 features of the old model
HYBRID = OLD + ANOMALY_FEATURES        # 47 features
TARGET = "y_5s"


def load_race(f_feat, neg_frac=None, rng=None):
    """Features + anomaly scores of one race, joined on (driver, second)."""
    cols = M.ID_COLS + M.NUMERIC + ["compound", "y_5s", "y_10s"]
    d = pd.read_parquet(f_feat, columns=cols)
    a = pd.read_parquet(ANOM / f_feat.parent.name / f_feat.name, columns=["driver", "session_time"] + ANOMALY_FEATURES)
    d = d.merge(a, on=["driver", "session_time"], how="left")
    if neg_frac is not None:
        d = d[(d[TARGET] == 1) | (rng.random(len(d)) < neg_frac)]
    d = M.prepare(d)
    for c in ANOMALY_FEATURES:
        d[c] = d[c].astype("float32")
    d[TARGET] = d[TARGET].astype("int64")
    return d


def load_season(year, neg_frac=None, seed=0):
    rng = np.random.default_rng(seed + year)
    return pd.concat([load_race(f, neg_frac, rng) for f in sorted((FEAT / str(year)).glob("*.parquet"))],
                     ignore_index=True)


def new_forest(n_estimators=150):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=12, min_samples_leaf=50,
                                  class_weight="balanced_subsample", n_jobs=4, random_state=0)


def fit_and_test(train, test, features, n_estimators=150):
    """Train on `train` (undersampled), score the full `test` season. Also returns the training
    ROC-AUC to measure overfitting (gap between train and test)."""
    m = new_forest(n_estimators).fit(train[features].fillna(-999), train[TARGET])
    train_auc = roc_auc_score(train[TARGET], m.predict_proba(train[features].fillna(-999))[:, 1])
    score = m.predict_proba(test[features].fillna(-999))[:, 1]
    res = M.evaluate(test[TARGET], score, test)
    res["train ROC-AUC"] = train_auc
    return m, res

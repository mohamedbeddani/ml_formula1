"""Hyperparameter search for the hybrid crash-risk model (condition 4: vary the hyperparameters).

Grid search: every combination of a small grid is trained on 2018-2023 (undersampled, 5 % of the
normal seconds + every pre-incident second) and scored on the FULL 2024 season (validation).
The best setting is picked on 2024 by PR-AUC, then tested ONCE on 2025-2026.
Results are written after every run, so the search can stop and resume without losing work.
"""
import gc
import time

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score

import hybrid_lib as HY
import models_lib as M

FEATS = HY.HYBRID              # 47 features: 39 old + 8 anomaly scores
TARGET = HY.TARGET             # y_5s: an incident starts within 5 seconds
CURRENT = {"algo": "RF", "max_depth": 12, "min_samples_leaf": 50, "max_features": "sqrt", "n_estimators": 150}


def grid():
    """Step 1: Random Forest, 3 depths x 2 leaf sizes x 2 feature shares (150 trees each).
    Step 2 (later, on the best RF): 50 and 300 trees. Step 3: Gradient Boosting, 2 x 2."""
    runs = []
    for depth in [8, 12, 16]:
        for leaf in [50, 200]:
            for mf in ["sqrt", 0.3]:
                runs.append({"algo": "RF", "max_depth": depth, "min_samples_leaf": leaf, "max_features": mf,
                             "n_estimators": 150})
    for lr in [0.03, 0.1]:
        for leaves in [15, 63]:
            runs.append({"algo": "GB", "learning_rate": lr, "max_leaf_nodes": leaves})
    return runs


def make_model(cfg):
    if cfg["algo"] == "RF":
        return RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                                      min_samples_leaf=cfg["min_samples_leaf"], max_features=cfg["max_features"],
                                      class_weight="balanced_subsample", n_jobs=4, random_state=0)
    return HistGradientBoostingClassifier(learning_rate=cfg["learning_rate"], max_leaf_nodes=cfg["max_leaf_nodes"],
                                          max_iter=200, min_samples_leaf=200, class_weight="balanced",
                                          random_state=0)


def name_of(cfg):
    if cfg["algo"] == "RF":
        return (f"RF depth={cfg['max_depth']} leaf={cfg['min_samples_leaf']} "
                f"feat={cfg['max_features']} trees={cfg['n_estimators']}")
    return f"GB lr={cfg['learning_rate']} leaves={cfg['max_leaf_nodes']}"


def run_one(cfg, train, val):
    """Train on `train`, score the full validation season. Returns the metrics + the overfitting gap."""
    t = time.time()
    m = make_model(cfg).fit(train[FEATS].fillna(-999), train[TARGET])
    fit_min = (time.time() - t) / 60
    train_auc = roc_auc_score(train[TARGET], m.predict_proba(train[FEATS].fillna(-999))[:, 1])
    score = m.predict_proba(val[FEATS].fillna(-999))[:, 1]
    res = M.evaluate(val[TARGET], score, val)
    res.update({"train ROC-AUC": train_auc, "gap (train - val ROC)": train_auc - res["ROC-AUC"],
                "fit minutes": fit_min})
    return m, res


def search(configs, train, val, res_file):
    """Run every configuration not already in `res_file` (resumable)."""
    rows = pd.read_csv(res_file).to_dict("records") if res_file.exists() else []
    done = {r["run"] for r in rows}
    for cfg in configs:
        name = name_of(cfg)
        if name in done:
            continue
        _, res = run_one(cfg, train, val)
        rows.append({"run": name, **cfg, **res})
        pd.DataFrame(rows).to_csv(res_file, index=False)
        print(f"{name:55s} PR-AUC={res['PR-AUC']:.5f}  ROC={res['ROC-AUC']:.3f}  "
              f"gap={res['gap (train - val ROC)']:.3f}  ({res['fit minutes']:.1f} min)", flush=True)
        gc.collect()
    return pd.DataFrame(rows)

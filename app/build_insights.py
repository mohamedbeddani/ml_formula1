"""Collects every result of the project into app/data/insights.json.
python app/build_insights.py   (a few seconds; no model training)"""
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features_meta as FM

ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).resolve().parent
DATA = APP / "data"
BUDGETS = [0.001, 0.005, 0.01, 0.05]
BUDGET_KEYS = {0.001: "0.1%", 0.005: "0.5%", 0.01: "1.0%", 0.05: "5.0%"}


def block(row, base):
    """One result block from a row of M.evaluate() output: metrics + accuracy at each alarm budget.
    Accuracy of 'alarm on the riskiest b of seconds' = 1 - b + 2*b*precision - base_rate."""
    out = {"roc": float(row["ROC-AUC"]), "pr": float(row["PR-AUC"]), "pr_x": float(row["PR-AUC / chance"]),
           "base": base, "always_no_accuracy": 1 - base, "budgets": {}}
    for b in BUDGETS:
        k = BUDGET_KEYS[b]
        prec = float(row[f"top {k}: precision"])
        out["budgets"][k] = {"alarm_share": b, "precision": prec, "lift": float(row[f"top {k}: lift"]),
                             "caught": float(row[f"top {k}: incidents caught"]),
                             "accuracy": 1 - b + 2 * b * prec - base}
    return out


# ---------------------------------------------------------------- results
val = pd.read_csv(ROOT / "models" / "validation_comparison.csv", index_col=0)
test_rf = pd.read_csv(ROOT / "models" / "test_results.csv", index_col=0)
hp = pd.read_csv(ROOT / "models" / "hparam_search" / "search_results.csv")
final = pd.read_csv(ROOT / "models" / "hparam_search" / "final_test.csv", index_col=0)
p2f = pd.read_csv(ROOT / "models" / "hybrid" / "past_to_future_results.csv", index_col=0)
rot = pd.read_csv(ROOT / "models" / "hybrid" / "rotation_results.csv")
rules = pd.read_csv(ROOT / "processed" / "association_rules" / "rules_checked.csv")
clean = pd.read_csv(ROOT / "processed" / "clean" / "cleaning_log.csv")
onsets = pd.read_parquet(ROOT / "processed" / "features" / "event_onsets.parquet")

VAL_BASE = 190 / 2284695
base_of = lambda r: float(r["PR-AUC"]) / float(r["PR-AUC / chance"])
hp_row = lambda name: hp[hp.run == name].iloc[0]
OLD_SET = "RF depth=12 leaf=50 feat=sqrt trees=150"
TUNED = "RF depth=8 leaf=200 feat=sqrt trees=300"

# times printed by notebook 06 (order of the cells: logistic regression, random forest, gradient boosting)
nb6 = json.load(open(ROOT / "notebooks" / "06_models.ipynb", encoding="utf-8"))
times = []
for c in nb6["cells"]:
    for o in c.get("outputs", []):
        times += re.findall(r"trained \+ evaluated in (\d+)s", "".join(o.get("text", [])))
t_lr, t_rf, t_gb = (int(x) / 60 for x in (times + ["0", "0", "0"])[:3])

fi = pd.Series(joblib.load(ROOT / "models" / "hparam_search" / "crash_risk_tuned.joblib")["model"].feature_importances_,
               index=FM.INFO.keys() if False else joblib.load(ROOT / "models" / "hparam_search" / "crash_risk_tuned.joblib")["features"])

models = [
    {"id": "logreg", "name": "Logistic Regression", "badge": "baseline", "kind": "supervised on weak labels",
     "features": 39, "feature_note": "base features + median imputation + scaling",
     "train": "2018–2023 · 565,957 rows (all 1,305 pre-incident seconds + 5 % of normal ones)",
     "settings": "class_weight = balanced, max_iter = 2000", "minutes": t_lr,
     "plain": "Draws one straight line between 'normal' and 'about to crash'. Simple, fast, easy to explain.",
     "how": "Multiplies every feature by a weight, adds them up and squashes the sum into 0–1. It can only learn "
            "straight-line rules, so it cannot see that 'slow' means different things on lap 1 and in the pits.",
     "why": "The baseline: if a complex model cannot beat it, the complexity is not worth it.",
     "val": block(val.loc["logistic_regression"], VAL_BASE)},
    {"id": "gb", "name": "Gradient Boosting", "badge": "comparison", "kind": "supervised on weak labels",
     "features": 39, "feature_note": "base features",
     "train": "2018–2023 · 565,957 rows (5 % of normal seconds)",
     "settings": "300 rounds, learning rate 0.05, 31 leaves, min leaf 100, L2 = 1", "minutes": t_gb,
     "plain": "Many small trees, each one fixing the mistakes of the previous ones.",
     "how": "Starts with a rough guess, then adds one tree at a time that corrects the current errors. Usually the "
            "strongest model on tables, but with only 1,305 positive seconds it memorises easily.",
     "why": "Tested to see whether boosting beats a forest. It did not, on this small, noisy problem.",
     "val": block(val.loc["gradient_boosting"], VAL_BASE)},
    {"id": "rf", "name": "Random Forest (base)", "badge": "first model", "kind": "supervised on weak labels",
     "features": 39, "feature_note": "speed, driver inputs, forces, traffic, race phase, tyres, weather, usual speed",
     "train": "2018–2023 · 565,957 rows (5 % of normal seconds)",
     "settings": "200 trees, max depth 12, min leaf 50, balanced_subsample", "minutes": t_rf,
     "plain": "200 decision trees vote. Each tree sees a random part of the data and the features.",
     "how": "Every tree asks yes/no questions ('speed < 120?', 'gap < 20 m?'). Averaging 200 different trees cancels "
            "their individual mistakes. It captures interactions that a straight line cannot.",
     "why": "Best of the three base models on 2024 (ROC-AUC 0.840). Became the starting point of the hybrid.",
     "val": block(val.loc["random_forest"], VAL_BASE),
     "test": block(test_rf["TEST 2025-2026"], base_of(test_rf["TEST 2025-2026"]))},
    {"id": "normal", "name": "Normal-driving model", "badge": "self-supervised", "kind": "self-supervised",
     "features": 18, "feature_note": "usual speed here, weather, tyres, lap, gap ahead, position, DRS...",
     "train": "2018–2023 · 11.3 million NORMAL seconds · no incident label at all",
     "settings": "3 quantile models (p10, p50, p90) × 6 seasons = 18 models, 200 rounds, 63 leaves", "minutes": None,
     "plain": "Learns what a normal speed looks like in each situation, as a range (lowest, typical, highest).",
     "how": "Quantile regression predicts the 10th, 50th and 90th percentile of the car's speed from the context. "
            "The target is the car's own speed, so no human label is needed: the data supervises itself. A race is "
            "scored with the models of the OTHER seasons only.",
     "why": "Gives a 'normal range' for every second. Measured: it knows rain widens the range from 16 to 28 km/h.",
     "extra": [["Inside the range on unseen seasons", "71.5 % (target 80 %)"],
               ["Above the range (2026 cars are faster)", "16.7 %"],
               ["Range width, dry / rain", "16 / 28 km/h"],
               ["Range width, gap < 20 m / > 50 m", "29 / 15 km/h"]]},
    {"id": "anomaly", "name": "Anomaly scores", "badge": "unsupervised", "kind": "unsupervised",
     "features": 8, "feature_note": "z, above, below, their 10 s maxima, mean |z|, share outside, range width",
     "train": "No training: computed from the normal-driving model's range",
     "settings": "10-second rolling window", "minutes": None,
     "plain": "How far outside its normal range is the car right now, and over the last 10 seconds?",
     "how": "Distance to the range measured in range widths: 0 = typical, 1 = one full width below. Learned without "
            "a single incident label.",
     "why": "Tests the idea that unusual driving warns of an incident. Result: slower than normal does (1.9× risk "
            "beyond half a width), faster than normal does not (ROC-AUC 0.49 = chance).",
     "extra": [["ROC-AUC, 'outside share' alone", "0.60"], ["ROC-AUC, 'below' alone", "0.57"],
               ["ROC-AUC, 'above' alone", "0.49 (no warning)"], ["Risk when > 0.5 width below", "1.9×"]]},
    {"id": "rules", "name": "Association rules (Apriori)", "badge": "unsupervised", "kind": "unsupervised",
     "features": 22, "feature_note": "22 yes/no conditions of a lap + the item INCIDENT",
     "train": f"≈ 200,000 green-flag laps · rules mined on 2018–2023, re-checked on 2024–2026",
     "settings": "min 500 laps, min 15 incidents, max 3 conditions per rule", "minutes": None,
     "plain": "Finds combinations of conditions that come with incidents more often than chance.",
     "how": "Apriori counts frequent combinations level by level, skipping any that contain a rare part. Each "
            "rule X → INCIDENT gets support, confidence and lift (how many times above the normal incident rate).",
     "why": "Readable patterns, and a lesson on luck: of 132 rules, only 33 still hold on new seasons.",
     "extra": [["Frequent condition sets", "526"], ["Rules found", str(len(rules))],
               ["Hold on 2024–26", str(int((rules.verdict == 'holds on new seasons').sum()))],
               ["Do not hold (luck)", str(int((rules.verdict == 'does not hold').sum()))]]},
    {"id": "hybrid", "name": "Hybrid Random Forest", "badge": "stacking", "kind": "weak supervision + self-supervised",
     "features": 47, "feature_note": "39 base features + 8 anomaly scores",
     "train": "2018–2023 · 566,091 rows (5 % of normal seconds)",
     "settings": "150 trees, max depth 12, min leaf 50", "minutes": float(hp_row(OLD_SET)["fit minutes"]),
     "plain": "The Random Forest, plus the anomaly scores as extra clues.",
     "how": "The anomaly scores become extra features, and the forest learns when to trust them (stacking). The "
            "normal-range width became the #2 feature of 47.",
     "why": "Beats the base model on 7 of 9 hidden seasons (mean ROC-AUC 0.756 → 0.767).",
     "val": block(hp_row(OLD_SET), VAL_BASE),
     "test": block(final["old settings"], base_of(final["old settings"]))},
    {"id": "tuned", "name": "Tuned Hybrid RF", "badge": "selected ⭐", "kind": "weak supervision + self-supervised",
     "features": 47, "feature_note": "39 base features + 8 anomaly scores",
     "train": "2018–2023 · 566,091 rows (5 % of normal seconds)",
     "settings": "300 trees, max depth 8, min leaf 200, √47 ≈ 7 features per split", "minutes": float(hp_row(TUNED)["fit minutes"]),
     "plain": "The same forest with better settings: simpler trees that memorise less.",
     "how": "A grid search over depth, leaf size, features per split and number of trees (18 runs) picked on 2024. "
            "Shallower trees (depth 8) with bigger leaves (200) over-fit less.",
     "why": "Best ROC-AUC on 2025–2026 (0.777) and a smaller overfitting gap (0.19 instead of 0.26). This model runs in the app.",
     "val": block(hp_row(TUNED), VAL_BASE),
     "test": block(final["tuned (best on 2024)"], base_of(final["tuned (best on 2024)"]))},
]
for m in models:
    for k in ("val", "test"):
        if k in m:
            m[k]["train_roc"] = None
if "train ROC-AUC" in hp.columns:
    models[0]["train_roc"] = None
tr = {"rf": 0.999, "hybrid": float(final.loc["train ROC-AUC", "old settings"]), "tuned": float(final.loc["train ROC-AUC", "tuned (best on 2024)"])}
for m in models:
    m["train_roc"] = tr.get(m["id"])

# ---------------------------------------------------------------- the rest
s = clean.drop(columns=["year", "race"]).sum()
steps = [
    ["1. Missing time", "Drop rows with no session time", int(s.s1_missing_time_removed), "removed"],
    ["2. Duplicates", "Keep the first sample per driver and timestamp", int(s.s2_duplicates_removed), "removed"],
    ["3. Throttle", "Clip to 0–100 %", int(s.s3_throttle_clipped), "clipped"],
    ["4. Gear", "Mask impossible gears (up to 128)", int(s.s4_gear_fixed), "fixed"],
    ["5. Acceleration", "Clip sensor noise to ±60 m/s²", int(s.s5_acc_x_clipped + s.s5_acc_y_clipped + s.s5_acc_z_clipped), "clipped"],
    ["6. Gap ahead", "Distances over 10 km become missing", int(s.s6_dist_ahead_set_nan), "set to NaN"],
    ["7. Distance", "Grid positions clipped at 0", int(s.s7_distance_clipped), "clipped"],
    ["8. Frozen sensor", "Remove constant-speed streaks over 3 s", int(s.s8_frozen_removed), "removed"],
    ["9. Track status", "Remove red flag, Safety Car / VSC, parked", int(s.s9_red_flag_removed + s.s9_sc_vsc_removed + s.s9_parked_removed), "removed"],
    ["10. Pit laps", "Keep, add in-lap / out-lap flags", int(s.s10_pit_lap_rows_flagged), "flagged"],
    ["11. After the crash", "Drop data after the car has stopped", int(s.s11_after_crash_removed), "removed"]]

baselines = [{"name": "Random scores", "val": block(val.loc["random"], VAL_BASE)},
             {"name": "Rule: slower than usual", "val": block(val.loc["rule: slower than usual"], VAL_BASE)}]

insights = {
    "models": models,
    "baselines": baselines,
    "pipeline": {"races": 191, "gb_raw": 30.8, "rows_before": int(s.rows_before), "rows_after": int(s.rows_after),
                 "car_seconds": 17681563, "incidents": len(onsets), "aligned": int(onsets.aligned.sum()),
                 "levels": {str(k): int(v) for k, v in onsets.level.value_counts().items()},
                 "positives_5s": 1861, "steps": steps},
    "rotation": [{"season": int(y), "old": float(g[g.model == "A old"]["ROC-AUC"].iloc[0]),
                  "hybrid": float(g[g.model == "C hybrid"]["ROC-AUC"].iloc[0]),
                  "incidents": int(g.incidents.iloc[0])} for y, g in rot.groupby("held_out")],
    "hparam": [{"run": r["run"], "algo": r["algo"],
                "depth": None if pd.isna(r.get("max_depth")) else int(r["max_depth"]),
                "leaf": None if pd.isna(r.get("min_samples_leaf")) else int(r["min_samples_leaf"]),
                "mf": None if pd.isna(r.get("max_features")) else str(r["max_features"]),
                "trees": None if pd.isna(r.get("n_estimators")) else int(r["n_estimators"]),
                "lr": None if pd.isna(r.get("learning_rate")) else float(r["learning_rate"]),
                "leaves": None if pd.isna(r.get("max_leaf_nodes")) else int(r["max_leaf_nodes"]),
                "pr": float(r["PR-AUC"]), "roc": float(r["ROC-AUC"]), "train_roc": float(r["train ROC-AUC"]),
                "gap": float(r["gap (train - val ROC)"]), "minutes": float(r["fit minutes"]),
                "caught1": float(r["top 1.0%: incidents caught"])} for _, r in hp.iterrows()],
    "rules": [{"rule": r.rule.replace("  ->  INCIDENT", ""), "laps": int(r.laps), "incidents": int(r.incidents),
               "lift": float(r.lift), "test_lift": None if pd.isna(r.test_lift) else float(r.test_lift),
               "test_incidents": int(r.test_incidents), "verdict": r.verdict, "adds": bool(r.adds_over_parts),
               "size": int(r["size"])} for _, r in rules.iterrows()],
    "importance": [{"feature": f, "value": float(v), "group": FM.INFO[f][0], "desc": FM.INFO[f][1], "unit": FM.INFO[f][2]}
                   for f, v in fi.sort_values(ascending=False).items()],
    "groups": FM.GROUPS,
    "feature_info": {f: {"group": g, "desc": d, "unit": u} for f, (g, d, u) in FM.INFO.items()},
}

DATA.mkdir(exist_ok=True)
(DATA / "insights.json").write_text(json.dumps(insights, ensure_ascii=False), encoding="utf-8")
print("written", DATA / "insights.json", len(models), "models")
for m in models:
    if "val" in m:
        b = m["val"]["budgets"]["1.0%"]
        print(f"{m['name']:28s} val ROC {m['val']['roc']:.3f}  acc@1% {b['accuracy']:.4f}  always-no {m['val']['always_no_accuracy']:.5f}")

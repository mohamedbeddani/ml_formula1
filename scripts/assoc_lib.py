"""Association rules (unsupervised): which COMBINATIONS of lap conditions come with incidents?

Transaction = one lap of one driver (the lap table of notebook 07, green-flag laps).
Items       = yes/no conditions known at the start of the lap + the item INCIDENT.
Rules       = {conditions} -> INCIDENT, found by Apriori, ranked by lift.
Found on 2018-2023, then checked on 2024-2026 (rules found by chance do not survive).
"""
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori

TRAIN_YEARS = range(2018, 2024)
TEST_YEARS = range(2024, 2027)


def make_transactions(L):
    """One row per lap, one True/False column per condition (an 'item')."""
    items = {
        "lap 1": L.lap == 1,
        "laps 2-5": L.lap.between(2, 5),
        "laps 6-20": L.lap.between(6, 20),
        "laps 21-40": L.lap.between(21, 40),
        "laps 41+": L.lap >= 41,
        "out-lap": L.out_lap.astype(bool),
        "tyres new (1-3 laps)": L.life.between(1, 3),
        "tyres 4-10 laps": L.life.between(4, 10),
        "tyres 11-20 laps": L.life.between(11, 20),
        "tyres old (21+ laps)": L.life >= 21,
        "soft": L.tyre == "soft",
        "medium": L.tyre == "medium",
        "hard": L.tyre == "hard",
        "intermediate": L.tyre == "inter",
        "wet tyres": L.tyre == "wet",
        "rain": L.rain == 1,
        "track cold (<25C)": L.track_temp < 25,
        "track hot (>45C)": L.track_temp > 45,
        "P1-3": L.position_prev_lap.between(1, 3),
        "P4-10": L.position_prev_lap.between(4, 10),
        "P11-15": L.position_prev_lap.between(11, 15),
        "P16+": L.position_prev_lap >= 16,
    }
    T = pd.DataFrame({k: v.fillna(False).astype(bool).to_numpy() for k, v in items.items()})
    T["INCIDENT"] = L.incident.astype(bool).to_numpy()
    T.insert(0, "year", L.year.to_numpy())
    return T


def mine_rules(T, min_laps=500, min_incidents=15, max_len=3):
    """Apriori on the CONDITION items (incidents are too rare for a normal minimum support: 0.35 %),
    then for every frequent condition set X: support, confidence and lift of X -> INCIDENT."""
    cond = T.drop(columns=["year", "INCIDENT"])
    n = len(T)
    base = T.INCIDENT.mean()
    freq = apriori(cond, min_support=min_laps / n, use_colnames=True, max_len=max_len)
    inc = T.INCIDENT.to_numpy()
    rows = []
    for _, r in freq.iterrows():
        mask = np.logical_and.reduce([cond[c].to_numpy() for c in r.itemsets])
        laps, incidents = int(mask.sum()), int(inc[mask].sum())
        if incidents < min_incidents:
            continue
        conf = incidents / laps
        rows.append({"rule": " + ".join(sorted(r.itemsets)) + "  ->  INCIDENT", "items": frozenset(r.itemsets),
                     "size": len(r.itemsets), "laps": laps, "incidents": incidents,
                     "support_X": laps / n, "support_rule": incidents / n,
                     "confidence": conf, "lift": conf / base})
    rules = pd.DataFrame(rows)
    # does a combination add something over its best single/pair part? (avoid 'lap 1 + medium' when 'lap 1' says it all)
    lift_of = dict(zip(rules["items"], rules["lift"]))
    def best_part_lift(items):
        parts = [lift_of[p] for p in lift_of if p < items]      # rules made of a strict subset of these items
        return max(parts) if parts else 1.0
    rules["best_part_lift"] = [best_part_lift(i) for i in rules["items"]]
    rules["adds_over_parts"] = rules["lift"] > rules["best_part_lift"] * 1.1
    return rules.sort_values("lift", ascending=False).reset_index(drop=True), len(freq), base


def check_rules(rules, T_test):
    """Same rules measured on seasons the mining never saw."""
    cond = T_test.drop(columns=["year", "INCIDENT"])
    inc = T_test.INCIDENT.to_numpy()
    base = inc.mean()
    out = []
    for items in rules["items"]:
        mask = np.logical_and.reduce([cond[c].to_numpy() for c in items])
        laps, incidents = int(mask.sum()), int(inc[mask].sum())
        out.append({"test_laps": laps, "test_incidents": incidents,
                    "test_lift": (incidents / laps / base) if laps else np.nan})
    r = pd.concat([rules.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    r["verdict"] = np.select(
        [r.test_incidents < 5, r.test_lift >= 1.5, r.test_lift < 1.1],
        ["? too few incidents in 2024-26", "holds on new seasons", "does not hold"], "weaker")
    return r

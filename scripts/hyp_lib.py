"""Hypothesis analysis: which conditions make an incident more likely, and what changes a driver's
"normal" speed. Reads existing processed data only (nothing is modified)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "processed"
NEUTRAL = {"4", "5", "6", "7"}          # SC, red flag, VSC, VSC ending
TYRES = {"SOFT": "soft", "SUPERSOFT": "soft", "ULTRASOFT": "soft", "HYPERSOFT": "soft", "MEDIUM": "medium",
         "HARD": "hard", "SUPERHARD": "hard", "INTERMEDIATE": "inter", "WET": "wet"}


# ------------------------------------------------------------------------------------------ laps
def build_lap_table():
    """One row per driver per lap, with the conditions KNOWN AT THE START of the lap, and whether an
    incident (level >= 1, not mechanical) happened on that lap."""
    L = pd.read_parquet(P / "laps.parquet", columns=["year", "race", "driver", "lap", "compound", "life", "pos",
                                                     "pout", "clock_lap_start"])
    L = L[~((L.year == 2018) & (L.race == "Australian Grand Prix"))]            # no clock / race control
    L["lap"] = L["lap"].astype(int)
    ev = pd.read_parquet(P / "events.parquet")
    ev = ev[~ev.mechanical.astype(bool) & ev.lap.notna()].copy()
    ev["lap"] = ev["lap"].astype(int)
    ev = ev.groupby(["year", "race", "driver", "lap"], as_index=False)["level"].max()

    # crash laps are often missing (the lap was never completed): rebuild them from the previous lap
    key = ["year", "race", "driver", "lap"]
    have = L[key].merge(ev[key], how="right", indicator=True)
    missing = have[have._merge == "right_only"][key]
    prev = missing.assign(lap=missing.lap - 1).merge(L, on=key, how="inner")
    rebuilt = prev.assign(lap=prev.lap + 1, life=prev.life + 1, pout=None, clock_lap_start=pd.NaT, rebuilt=True)
    L = pd.concat([L.assign(rebuilt=False), rebuilt], ignore_index=True).sort_values(key).reset_index(drop=True)

    # position at the end of the PREVIOUS lap (known now)
    p = L[key + ["pos"]].assign(lap=lambda d: d.lap + 1).rename(columns={"pos": "position_prev_lap"})
    L = L.merge(p, on=key, how="left")
    # rebuilt laps have no clock: take previous lap start + its duration is unknown -> use previous start
    L["clock_lap_start"] = L.groupby(["year", "race", "driver"]).clock_lap_start.ffill()

    # track status and weather at the start of the lap
    ts = pd.read_parquet(P / "track_status.parquet")
    w = pd.read_parquet(P / "weather.parquet")
    out = []
    for (y, r), g in L.groupby(["year", "race"]):
        g = g.sort_values("clock_lap_start")
        t = ts[(ts.year == y) & (ts.race == r)].sort_values("clock")[["clock", "status"]]
        ww = w[(w.year == y) & (w.race == r)].sort_values("clock")[["clock", "rainfall", "track_temp", "air_temp"]]
        ok = g.clock_lap_start.notna()
        gg = g[ok]
        if len(t):
            gg = pd.merge_asof(gg, t.rename(columns={"clock": "clock_lap_start"}), on="clock_lap_start", direction="backward")
        if len(ww):
            gg = pd.merge_asof(gg, ww.rename(columns={"clock": "clock_lap_start"}), on="clock_lap_start", direction="backward")
        out.append(pd.concat([gg, g[~ok]], ignore_index=True))
    L = pd.concat(out, ignore_index=True)
    L["status"] = L["status"].astype(str).str[:1]
    L["rain"] = L["rainfall"].astype(str).map({"True": 1, "False": 0})

    L = L.merge(ev, on=key, how="left")
    L["incident"] = L.level.notna().astype(int)
    L["incident_lvl2"] = (L.level >= 2).astype(int)
    L["out_lap"] = L.pout.notna() & ~L.rebuilt
    L["tyre"] = L.compound.map(TYRES).fillna("unknown")
    # keep green-flag laps only (lap STARTED under green / yellow)
    L = L[~L.status.isin(NEUTRAL)].reset_index(drop=True)
    return L


def add_groups(L):
    L = L.copy()
    L["race_phase"] = pd.cut(L.lap, [0, 1, 5, 20, 40, 200], labels=["lap 1", "laps 2-5", "laps 6-20", "laps 21-40", "laps 41+"])
    L["lap_type"] = np.where(L.out_lap, "out-lap (cold tyres)", "normal lap")
    L["tyre_age"] = pd.cut(L.life, [0, 3, 10, 20, 30, 200], labels=["1-3 laps", "4-10 laps", "11-20 laps", "21-30 laps", "31+ laps"])
    L["tyre_type"] = L.tyre
    L["weather"] = L.rain.map({1: "rain", 0: "dry"})
    L["track_temp_group"] = pd.cut(L.track_temp, [-50, 25, 35, 45, 100], labels=["< 25 C", "25-35 C", "35-45 C", "> 45 C"])
    L["position_group"] = pd.cut(L.position_prev_lap, [0, 3, 10, 15, 30], labels=["P1-3", "P4-10", "P11-15", "P16+"])
    return L


FACTORS = {  # factor -> reference group (the "normal" situation we compare with)
    "race_phase": "laps 21-40", "lap_type": "normal lap", "tyre_age": "4-10 laps", "tyre_type": "medium",
    "weather": "dry", "track_temp_group": "35-45 C", "position_group": "P4-10",
}


def rate_table(L, factor, ref, outcome="incident"):
    """incidents per 1000 laps per group, ratio vs reference, and the SAME-DRIVER ratio:
    observed / expected, where expected uses each driver's own overall incident rate."""
    drv_rate = L.groupby("driver")[outcome].mean()
    L = L.assign(expected=L.driver.map(drv_rate))
    g = L.groupby(factor, observed=True).agg(laps=(outcome, "size"), incidents=(outcome, "sum"), expected=("expected", "sum"))
    g["per_1000_laps"] = g.incidents / g.laps * 1000
    g["ratio_vs_ref"] = g.per_1000_laps / g.loc[ref, "per_1000_laps"]
    g["obs_over_exp"] = g.incidents / g.expected
    g["same_driver_ratio"] = g.obs_over_exp / g.loc[ref, "obs_over_exp"]

    def verdict(row):
        if row.name == ref:
            return "reference"
        if row.incidents < 20:
            return "? too few incidents"
        hi = row.ratio_vs_ref >= 1.5 and row.same_driver_ratio >= 1.5
        lo = row.ratio_vs_ref <= 1 / 1.5 and row.same_driver_ratio <= 1 / 1.5
        flat = 1 / 1.5 < row.ratio_vs_ref < 1.5 and 1 / 1.5 < row.same_driver_ratio < 1.5
        if hi:
            return "more risk (confirmed)"
        if lo:
            return "less risk (confirmed)"
        if flat:
            return "no clear effect"
        return "? mixed (changes with same-driver check)"
    g["verdict"] = g.apply(verdict, axis=1)
    return g.drop(columns=["expected", "obs_over_exp"])


# ------------------------------------------------------------------------------------ per second
SEC_COLS = ["year", "race", "driver", "session_time", "lap", "speed", "usual_speed", "speed_deficit",
            "dist_ahead_min_10s", "dist_ahead", "tyre_age_laps", "compound", "rainfall", "track_temp",
            "position_prev_lap", "is_out_lap", "drs", "seconds_to_event", "y_5s", "y_10s"]
OVER_BINS = [-1e9, 0, 5, 10, 20, 1e9]
OVER_LABELS = ["not faster", "+0-5 km/h", "+5-10 km/h", "+10-20 km/h", "> +20 km/h"]
GAP_BINS = [-1, 5, 10, 20, 50, 200, 1e9]
GAP_LABELS = ["< 5 m", "5-10 m", "10-20 m", "20-50 m", "50-200 m", "> 200 m"]


def second_level(feature_files, sample_frac=0.02, seed=0):
    """Streams all feature files. For every second: how much FASTER than usual the car was at its
    fastest moment of the last 10 s (`over_10s`). Returns counts per bin, all pre-incident rows,
    and a random sample of all rows (for distributions)."""
    rng = np.random.default_rng(seed)
    counts_over, counts_gap, pre, samp = [], [], [], []
    for f in feature_files:
        d = pd.read_parquet(f, columns=SEC_COLS).sort_values(["driver", "session_time"])
        # labels are stored as int8 (max 127): sums would overflow and turn negative -> widen first
        d["y_5s"] = d["y_5s"].astype("int64")
        d["y_10s"] = d["y_10s"].astype("int64")
        d["excess"] = d.speed - d.usual_speed                      # + = faster than usual here
        d["over_10s"] = d.groupby("driver").excess.transform(lambda s: s.rolling(10, min_periods=1).max())
        d["over_bin"] = pd.cut(d.over_10s.fillna(-1e8), OVER_BINS, labels=OVER_LABELS)
        d["gap_bin"] = pd.cut(d.dist_ahead_min_10s.fillna(1e8), GAP_BINS, labels=GAP_LABELS)
        counts_over.append(d.groupby("over_bin", observed=False)[["y_5s"]].agg(["size", "sum"]))
        counts_gap.append(d.groupby("gap_bin", observed=False)[["y_5s"]].agg(["size", "sum"]))
        pre.append(d[d.y_10s == 1])
        samp.append(d[rng.random(len(d)) < sample_frac])
    def finish(parts):
        c = sum(p.droplevel(0, axis=1) for p in parts)
        c.columns = ["seconds", "pre_incident_seconds"]
        c["per_100k_seconds"] = c.pre_incident_seconds / c.seconds * 1e5
        base = c.pre_incident_seconds.sum() / c.seconds.sum() * 1e5
        c["ratio_vs_average"] = c.per_100k_seconds / base
        return c
    return finish(counts_over), finish(counts_gap), pd.concat(pre, ignore_index=True), pd.concat(samp, ignore_index=True)


def residual_shift(sample):
    """How the 'normal' speed moves with each condition: median and spread (p10-p90) of
    (speed - usual speed at the same point) per group. Big shift = the condition changes 'normal'."""
    s = sample.dropna(subset=["excess"]).copy()
    s["tyre_age"] = pd.cut(s.tyre_age_laps, [0, 3, 10, 20, 30, 200], labels=["1-3", "4-10", "11-20", "21-30", "31+"])
    s["tyre_type"] = s.compound.map(TYRES).fillna("unknown")
    s["weather"] = s.rainfall.map({1.0: "rain", 0.0: "dry"})
    s["race_phase"] = pd.cut(s.lap, [0, 5, 20, 40, 200], labels=["laps 2-5", "laps 6-20", "laps 21-40", "laps 41+"])
    s["gap_ahead"] = pd.cut(s.dist_ahead.fillna(1e8), [-1, 20, 50, 200, 1e9], labels=["< 20 m (slipstream)", "20-50 m", "50-200 m", "> 200 m / none"])
    s["position_group"] = pd.cut(s.position_prev_lap, [0, 3, 10, 15, 30], labels=["P1-3", "P4-10", "P11-15", "P16+"])
    s["out_lap"] = np.where(s.is_out_lap == 1, "out-lap", "normal lap")
    rows = []
    for factor in ["tyre_age", "tyre_type", "weather", "race_phase", "gap_ahead", "position_group", "out_lap"]:
        g = s.groupby(factor, observed=True).excess
        t = pd.DataFrame({"seconds": g.size(), "median_shift_kmh": g.median(),
                          "p10": g.quantile(0.10), "p90": g.quantile(0.90)})
        t["normal_range_width"] = t.p90 - t.p10
        t.insert(0, "factor", factor)
        rows.append(t.reset_index().rename(columns={factor: "group"}))
    return pd.concat(rows, ignore_index=True)

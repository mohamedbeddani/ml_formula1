"""Stage 4 - LABELS + FEATURES for the live crash-risk model.

For every car, every second of green-flag driving, we build one row:
  * features = what happened in the previous 10 seconds (+ tyres, weather, lap context)
  * labels   = will this car have an incident in the next 5 / 10 seconds?

Pipeline per race:
  1. resample the cleaned sensor data to a fixed 4 Hz grid (sample-and-hold, no interpolation,
     gaps > 0.5 s stay empty)
  2. speed profile: how fast this driver usually goes at each 10 m of the lap
  3. find the exact onset second of every incident (label alignment)
  4. rolling 10-second features on the grid, keep one row per second
  5. labels + drop ambiguous rows (in-incident, unaligned incidents)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "processed" / "clean"
FEAT = ROOT / "processed" / "features"

DT = 0.25                      # grid step (s) -> 4 Hz
WIN = int(10 / DT)             # 10-second window = 40 grid points
MIN_COVER = int(0.75 * WIN)    # need at least 7.5 s of real data in the window
HOLD_TOL = 0.5                 # a grid point takes the last sample if it is at most 0.5 s old
HORIZONS = (5, 10)             # label horizons in seconds
BIN_M = 10                     # distance bin for the speed profile (metres)
DEFICIT_ONSET = 20             # km/h below the driver's usual speed = loss of pace
ONSET_HOLD = 4                 # ...for 4 grid points (1 s) in a row
POST_EVENT_S = 30              # seconds after an onset that are "in the incident"
NUM_COLS = ["lap", "speed", "rpm", "throttle", "distance", "rel_distance", "acc_x", "acc_y", "acc_z",
            "gear", "brake", "drs", "dist_ahead", "is_out_lap"]


# --------------------------------------------------------------------------------------- 1. grid
def resample_driver(g):
    """4 Hz grid for one driver. Each grid point takes the most recent real sample if it is at most
    HOLD_TOL old; otherwise it stays empty (NaN). Nothing is interpolated or invented."""
    g = g.sort_values("session_time")
    start = np.ceil(g.session_time.iloc[0] / DT) * DT
    grid = pd.DataFrame({"session_time": np.arange(start, g.session_time.iloc[-1] + 1e-9, DT)})
    src = g[["session_time"] + NUM_COLS].copy()
    for c in ["lap", "gear", "brake", "drs"]:
        src[c] = src[c].astype("float32")
    src["is_out_lap"] = src["is_out_lap"].astype("float32")
    out = pd.merge_asof(grid, src, on="session_time", direction="backward", tolerance=HOLD_TOL)
    out.insert(0, "driver", g.driver.iloc[0])
    return out


def build_grid(clean):
    return pd.concat([resample_driver(g) for _, g in clean.groupby("driver", observed=True)], ignore_index=True)


# ------------------------------------------------------------------------------- 2. speed profile
def _valid_profile_rows(clean):
    """laps used to learn 'normal' speed: not lap 1 (standing start), not in/out laps (pit lane)."""
    return clean[(clean.lap > 1) & ~clean.is_in_lap & ~clean.is_out_lap]


def profile_full(clean):
    """Median speed of each driver at each 10 m of the lap over the WHOLE race.
    Used only to locate incidents (labelling), never as a model feature (it knows the future)."""
    v = _valid_profile_rows(clean)
    return v.assign(bin=(v.distance // BIN_M).astype(int)).groupby(["driver", "bin"], observed=True).speed.median()


def profile_causal(clean):
    """Same idea but only from PREVIOUS laps (expanding median, shifted by one lap): what the model may
    know in real time. Returns a long table driver, lap, bin -> usual_speed."""
    v = _valid_profile_rows(clean)
    v = v.assign(bin=(v.distance // BIN_M).astype(int))
    per_lap = v.groupby(["driver", "lap", "bin"], observed=True).speed.mean()
    out = []
    for drv, s in per_lap.groupby(level=0, observed=True):
        piv = s.droplevel(0).unstack("bin").sort_index()
        all_laps = range(int(piv.index.min()), int(clean[clean.driver == drv].lap.max()) + 1)
        piv = piv.reindex(all_laps)
        usual = piv.expanding(min_periods=3).median().shift(1)    # laps strictly before the current one
        usual = usual.stack().rename("usual_speed").reset_index().rename(columns={"level_0": "lap"})
        usual.insert(0, "driver", drv)
        out.append(usual)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["driver", "lap", "bin", "usual_speed"])


# -------------------------------------------------------------------------- 3. incident onset
def race_t0(clean):
    """UTC time of session_time = 0 (to convert event clocks into session time)."""
    return (clean.clock - pd.to_timedelta(clean.session_time, unit="s")).median()


def find_onsets(grid, events_race, prof_full, t0):
    """Exact second where each incident starts.
    Method: inside a search window, the first moment the car is >= 25 km/h slower than this driver
    usually is at the same point of the track, for at least 1 second.
    Windows: crash with exact stop time -> [stop-30 s, stop]; event with a race-control message ->
             [message-60 s, message+5 s]; otherwise the whole event lap."""
    ev = events_race[~events_race.mechanical.astype(bool)].copy()
    rows = []
    gi = grid.assign(bin=(grid.distance // BIN_M))
    for _, e in ev.iterrows():
        g = gi[gi.driver.astype(str) == e.driver]
        stop_st = (pd.Timestamp(e.stop_clock) - t0).total_seconds() if e.exact_time_known and pd.notna(e.stop_clock) else None
        msg = pd.to_datetime(str(e.msg_time)[:26], errors="coerce") if e.msg_time is not None else pd.NaT
        msg_st = (msg - t0).total_seconds() if pd.notna(msg) else None
        if stop_st is not None:
            w = g[(g.session_time >= stop_st - 30) & (g.session_time <= stop_st)]; method = "stop_window"
        elif msg_st is not None:
            w = g[(g.session_time >= msg_st - 60) & (g.session_time <= msg_st + 5)]; method = "message_window"
        elif pd.notna(e.lap):
            w = g[g.lap == e.lap]; method = "lap_window"
        else:
            w = g.iloc[0:0]; method = "no_window"
        onset, max_def = np.nan, np.nan
        if len(w):
            key = pd.MultiIndex.from_arrays([w.driver.astype(str), w.bin.fillna(-1).astype(int)])
            usual = prof_full.reindex(key).to_numpy()
            deficit = usual - w.speed.to_numpy()
            max_def = np.nanmax(deficit) if np.isfinite(deficit).any() else np.nan
            slow = np.nan_to_num(deficit, nan=0) >= DEFICIT_ONSET
            run = pd.Series(slow).rolling(ONSET_HOLD).sum().to_numpy() >= ONSET_HOLD
            if run.any():
                first_slow = w.session_time.to_numpy()[np.argmax(run) - ONSET_HOLD + 1]
                # the car is already 20 km/h too slow here; the incident started a bit earlier,
                # at the last speed peak of the previous 3 seconds (e.g. Albon: braking from 276 km/h)
                back = w[(w.session_time >= first_slow - 3) & (w.session_time <= first_slow)]
                onset = back.loc[back.speed.idxmax(), "session_time"] if back.speed.notna().any() else first_slow
            elif stop_st is not None:   # fallback: last moment at top speed before the stop
                last10 = w[w.session_time >= stop_st - 10]
                if len(last10) and last10.speed.notna().any():
                    onset = last10.loc[last10.speed.idxmax(), "session_time"]; method = "peak_before_stop"
        rows.append(dict(year=e.year, race=e.race, driver=e.driver, lap=e.lap, level=e.level, type=e.type,
                         confidence=e.confidence, method=method, onset_st=onset, max_deficit=max_def,
                         stop_st=stop_st, msg_st=msg_st, aligned=pd.notna(onset)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- 4. features
def rolling_features(grid):
    """10-second window features per driver (computed on the 4 Hz grid)."""
    out = []
    for drv, g in grid.groupby("driver", sort=False):
        g = g.reset_index(drop=True)
        r = lambda s: s.rolling(WIN, min_periods=MIN_COVER)
        f = pd.DataFrame({"driver": g.driver, "session_time": g.session_time})
        f["coverage_10s"] = g.speed.notna().rolling(WIN).sum() / WIN
        f["speed"] = g.speed
        f["speed_mean_10s"] = r(g.speed).mean()
        f["speed_min_10s"] = r(g.speed).min()
        f["speed_max_10s"] = r(g.speed).max()
        f["speed_std_10s"] = r(g.speed).std()
        f["speed_change_2s"] = g.speed - g.speed.shift(int(2 / DT))
        f["speed_change_10s"] = g.speed - g.speed.shift(WIN)
        f["throttle_mean_10s"] = r(g.throttle).mean()
        f["throttle_std_10s"] = r(g.throttle).std()
        f["brake_frac_10s"] = r(g.brake).mean()
        f["throttle_brake_overlap_10s"] = r(((g.throttle > 10) & (g.brake > 0)).astype(float).where(g.speed.notna())).mean()
        f["rpm_mean_10s"] = r(g.rpm).mean()
        f["gear"] = g.gear
        f["gear_changes_10s"] = r((g.gear.diff().abs() > 0).astype(float).where(g.gear.notna())).sum()
        f["acc_x_min_10s"] = r(g.acc_x).min()
        f["acc_x_max_10s"] = r(g.acc_x).max()
        f["acc_y_absmax_10s"] = r(g.acc_y.abs()).max()
        f["acc_y_std_10s"] = r(g.acc_y).std()
        f["acc_z_std_10s"] = r(g.acc_z).std()
        f["dist_ahead"] = g.dist_ahead
        f["dist_ahead_min_10s"] = g.dist_ahead.rolling(WIN, min_periods=1).min()
        f["drs"] = g.drs
        f["lap"] = g.lap
        f["distance"] = g.distance
        f["rel_distance"] = g.rel_distance
        f["is_out_lap"] = g.is_out_lap
        out.append(f)
    return pd.concat(out, ignore_index=True)


def add_context(feat, laps_race, weather_race, prof_causal, year, race):
    """tyres / position (lap table), weather (last reading before), usual-speed deficit (previous laps)."""
    feat = feat.copy()
    feat["lap"] = feat["lap"].round().astype("Int64")
    lr = laps_race[["driver", "lap", "compound", "life", "pos"]].copy()
    lr["lap"] = lr["lap"].astype("Int64")
    # LEAKAGE FIX (found in stage 5): `pos` is the position at the END of the lap. A car that crashes
    # never finishes that lap, so its `pos` is empty -> it reveals the crash in advance.
    # We use the position at the end of the PREVIOUS lap, which is known at that moment.
    prev = lr[["driver", "lap", "pos"]].assign(lap=lambda d: d["lap"] + 1).rename(columns={"pos": "position_prev_lap"})
    lr = lr.drop(columns=["pos"]).merge(prev, on=["driver", "lap"], how="left")
    feat = feat.merge(lr.rename(columns={"life": "tyre_age_laps"}), on=["driver", "lap"], how="left")
    w = weather_race[["session_time", "air_temp", "track_temp", "humidity", "rainfall", "wind_speed"]].sort_values("session_time")
    w = w.assign(rainfall=w.rainfall.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype("float32"))
    feat = pd.merge_asof(feat.sort_values("session_time"), w, on="session_time", direction="backward")
    feat["bin"] = (feat.distance // BIN_M).astype("Int64")
    pc = prof_causal.copy()
    pc["lap"] = pc["lap"].astype("Int64"); pc["bin"] = pc["bin"].astype("Int64")
    feat = feat.merge(pc, on=["driver", "lap", "bin"], how="left")
    feat["speed_deficit"] = feat.usual_speed - feat.speed
    feat = feat.drop(columns=["bin"]).sort_values(["driver", "session_time"]).reset_index(drop=True)
    # deficit over the last 10 s (rows are 1 s apart after the 1 Hz selection -> 10 rows)
    feat["speed_deficit_max_10s"] = feat.groupby("driver").speed_deficit.transform(lambda s: s.rolling(10, min_periods=1).max())
    feat.insert(0, "race", race)
    feat.insert(0, "year", year)
    return feat


# ------------------------------------------------------------------------------------- 5. labels
def add_labels(feat, onsets, events_race, t0):
    """y_5s / y_10s = an incident (level >= 1) starts within the next 5 / 10 seconds.
    Rows removed: in an incident (0-30 s after its onset) and around incidents we could not time
    (we cannot say if those seconds are positive or negative)."""
    feat = feat.copy()
    feat["seconds_to_event"] = np.nan
    feat["event_level"] = 0
    drop = pd.Series(False, index=feat.index)
    st = feat.session_time
    for _, o in onsets.iterrows():
        mine = feat.driver.astype(str) == o.driver
        if o.aligned:
            tte = o.onset_st - st
            ahead = mine & (tte > 0) & (tte <= max(HORIZONS))
            closer = ahead & (feat.seconds_to_event.isna() | (tte < feat.seconds_to_event))
            feat.loc[closer, "seconds_to_event"] = tte[closer]
            feat.loc[closer, "event_level"] = o.level
            drop |= mine & (st >= o.onset_st) & (st <= o.onset_st + POST_EVENT_S)
        else:   # unaligned -> ambiguous area
            if pd.notna(o.msg_st):
                drop |= mine & (st >= o.msg_st - 90) & (st <= o.msg_st + POST_EVENT_S)
            elif pd.notna(o.lap):
                drop |= mine & (feat.lap == o.lap)
    for h in HORIZONS:
        feat[f"y_{h}s"] = (feat.seconds_to_event <= h).fillna(False).astype("int8")
    n_drop = int(drop.sum())
    return feat[~drop].reset_index(drop=True), n_drop


# --------------------------------------------------------------------------------------- driver
def build_race(year, race, laps, weather, events):
    clean = pd.read_parquet(CLEAN / str(year) / f"{race}.parquet")
    laps_race = laps[(laps.year == year) & (laps.race == race)]
    weather_race = weather[(weather.year == year) & (weather.race == race)]
    events_race = events[(events.year == year) & (events.race == race)]
    t0 = race_t0(clean)
    grid = build_grid(clean)
    prof_f, prof_c = profile_full(clean), profile_causal(clean)
    onsets = find_onsets(grid, events_race, prof_f, t0) if len(events_race) else pd.DataFrame(
        columns=["driver", "level", "aligned", "onset_st", "msg_st", "lap"])
    feat = rolling_features(grid)
    # one row per second, only where the car is really there and the window has enough data
    whole = np.isclose(feat.session_time % 1, 0) | np.isclose(feat.session_time % 1, 1)
    feat = feat[whole & feat.speed.notna() & (feat.coverage_10s >= 0.75)]
    feat = add_context(feat, laps_race, weather_race, prof_c, year, race)
    feat, n_drop = add_labels(feat, onsets, events_race, t0)
    stats = dict(year=year, race=race, clean_rows=len(clean), grid_rows=len(grid), feature_rows=len(feat),
                 dropped_ambiguous=n_drop, events=len(onsets),
                 aligned=int(onsets.aligned.sum()) if len(onsets) else 0,
                 y_5s=int(feat.y_5s.sum()), y_10s=int(feat.y_10s.sum()))
    return feat, onsets, stats

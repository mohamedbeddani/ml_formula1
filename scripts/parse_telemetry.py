"""Stage 2 - PARSE: convert the TracingInsights race JSON files into tables (Parquet).

Outputs (in processed/):
  telemetry/<year>/<race>.parquet   one row per sensor sample (car x ~0.14 s)
  laps.parquet                      one row per driver per lap (tyres, position, pit, sectors...)
  weather.parquet                   one row per weather reading (~1 per minute)
  track_status.parquet              timeline of green / yellow / SC / VSC / red per race

Rule of this stage: convert faithfully, do NOT clean. Odd values (throttle 104 %, frozen speed,
duplicate timestamps) are kept as they are; cleaning is stage 3.
Every table carries `session_time` (seconds on the session clock) and `clock` (UTC), the common
key used later to join sensors, laps, weather, track status and incident events.
Usage: python parse_telemetry.py [workers]
"""
import ast
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TI = os.path.join(ROOT, "raw", "tracinginsights")
OUT = os.path.join(ROOT, "processed")
TEL_OUT = os.path.join(OUT, "telemetry")

FLOAT_COLS = ["speed", "rpm", "throttle", "distance", "rel_distance", "x", "y", "z", "acc_x", "acc_y", "acc_z"]


def num(v):
    """'None' / None / '' -> NaN, otherwise float."""
    if v is None or v == "None" or v == "":
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def as_dict(v):
    return ast.literal_eval(v) if isinstance(v, str) else v


def parse_race(year, race):
    rdir = os.path.join(TI, str(year), race, "Race")
    out_dir = os.path.join(TEL_OUT, str(year))
    out_file = os.path.join(out_dir, f"{race}.parquet")
    info = load(os.path.join(rdir, "session_info.json")) if os.path.exists(os.path.join(rdir, "session_info.json")) else {}
    t0 = pd.Timestamp(info["t0_date"]) if info.get("t0_date") else None   # session clock zero, UTC
    numbers = {}
    if os.path.exists(os.path.join(rdir, "drivers.json")):
        for d in load(os.path.join(rdir, "drivers.json"))["drivers"]:
            if d.get("dn") not in (None, "None", ""):   # 2018 files have no car number here
                numbers[d["driver"]] = int(d["dn"])

    def clock(st):
        return (t0 + pd.to_timedelta(st, unit="s")) if t0 is not None else pd.NaT

    # ---- laps -------------------------------------------------------------------------------
    lap_rows = []
    drivers = sorted(d for d in os.listdir(rdir) if os.path.isdir(os.path.join(rdir, d)))
    lap_start = {}   # (driver, lap) -> session time of lap start
    for drv in drivers:
        lp = os.path.join(rdir, drv, "laptimes.json")
        if not os.path.exists(lp):
            continue
        L = load(lp)
        if drv not in numbers and L.get("dNum"):   # fallback: car number from the lap table
            v = next((x for x in L["dNum"] if x not in (None, "None", "")), None)
            if v is not None:
                numbers[drv] = int(float(v))
        skip ={"drv", "team", "wT", "wAT", "wH", "wP", "wR", "wTT", "wWD", "wWS", "ms1", "ms2", "ms3"}
        for i in range(len(L["lap"])):
            row = {k: L[k][i] for k in L if k not in skip and isinstance(L[k], list) and i < len(L[k])}
            row = {k: (None if v == "None" else v) for k, v in row.items()}
            lap_rows.append(dict(year=year, race=race, driver=drv, team=L["team"][i] if "team" in L else None, **row))
            lap_start[(drv, L["lap"][i])] = num(L["lST"][i])
    laps = pd.DataFrame(lap_rows)

    # ---- telemetry ----------------------------------------------------------------------------
    n_files = n_rows = n_no_start = n_uneven = 0
    if not os.path.exists(out_file):
        parts = []
        for drv in drivers:
            files = glob.glob(os.path.join(rdir, drv, "*_tel.json"))
            for f in files:
                lap = int(os.path.basename(f).split("_")[0])
                t = load(f)["tel"]
                n = len(t["time"])
                if n == 0:
                    continue
                n_files += 1
                # a few files have columns whose length differs from `time` (e.g. 3 samples but 9 acc_y
                # values): those values cannot be matched to samples -> that column is left empty (NaN)
                bad = [c for c, v in t.items() if isinstance(v, list) and len(v) != n]
                if bad:
                    n_uneven += 1
                    for c in bad:
                        t[c] = [None] * n
                df = pd.DataFrame({c: np.asarray([num(v) for v in t[c]], dtype=np.float32) for c in FLOAT_COLS if c in t})
                df.insert(0, "t_lap", np.asarray(t["time"], dtype=np.float64))
                ints = lambda vals: pd.array([None if v in (None, "None", "") else int(float(v)) for v in vals], dtype="Int16")
                df["gear"] = ints(t["gear"])    # raw values include glitches like 128
                df["brake"] = pd.array([None if b in (None, "None", "") else int(bool(b)) for b in t["brake"]], dtype="Int8")
                df["drs"] = ints(t["drs"])
                df["driver_ahead"] = pd.array([None if v in (None, "None", "") else int(float(v)) for v in t["DriverAhead"]], dtype="Int16")
                df["dist_ahead"] = np.asarray([num(v) for v in t["DistanceToDriverAhead"]], dtype=np.float32)
                st0 = lap_start.get((drv, lap), np.nan)
                if np.isnan(st0):
                    n_no_start += 1
                df.insert(0, "session_time", st0 + df.t_lap)
                df.insert(0, "lap", np.int16(lap))
                df.insert(0, "car_number", np.int16(numbers.get(drv, -1)))
                df.insert(0, "driver", drv)
                parts.append(df)
        if parts:
            tel = pd.concat(parts, ignore_index=True)
            tel.insert(0, "race", race)
            tel.insert(0, "year", np.int16(year))
            tel.insert(5, "clock", clock(tel.session_time) if t0 is not None else pd.NaT)
            tel["driver"] = tel.driver.astype("category")
            tel["race"] = tel.race.astype("category")
            tel = tel.sort_values(["driver", "session_time", "lap", "t_lap"], kind="stable").reset_index(drop=True)
            n_rows = len(tel)
            os.makedirs(out_dir, exist_ok=True)
            tel.to_parquet(out_file + ".part", index=False, compression="zstd")
            os.replace(out_file + ".part", out_file)
            del tel, parts
    else:
        n_rows = -1  # already done

    # ---- weather ------------------------------------------------------------------------------
    weather = pd.DataFrame()
    wp = os.path.join(rdir, "weather.json")
    if os.path.exists(wp):
        w = load(wp)
        weather = pd.DataFrame({"session_time": [num(v) for v in w["wT"]], "air_temp": w["wAT"], "track_temp": w["wTT"],
                                "humidity": w["wH"], "pressure": w["wP"], "rainfall": w["wR"],
                                "wind_dir": w["wWD"], "wind_speed": w["wWS"]})
        weather.insert(0, "race", race)
        weather.insert(0, "year", year)
        weather["clock"] = clock(weather.session_time)

    # ---- track status -------------------------------------------------------------------------
    ts = pd.DataFrame()
    if info.get("track_status"):
        d = as_dict(info["track_status"])
        ts = pd.DataFrame({"session_time": d["Time"], "status": d["Status"], "message": d["Message"]})
        ts.insert(0, "race", race)
        ts.insert(0, "year", year)
        ts["clock"] = clock(ts.session_time)

    if len(laps):
        laps["clock_lap_start"] = clock(pd.to_numeric(laps.lST, errors="coerce"))
    return dict(year=year, race=race, files=n_files, rows=n_rows, laps_without_start=n_no_start,
                files_uneven_columns=n_uneven,
                has_t0=t0 is not None, laps=laps, weather=weather, track_status=ts)


def main(workers):
    races = sorted((int(p.split(os.sep)[-3]), p.split(os.sep)[-2])
                   for p in glob.glob(os.path.join(TI, "*", "*", "Race")) if p.split(os.sep)[-3].isdigit())
    races = [r for r in races if glob.glob(os.path.join(TI, str(r[0]), r[1], "Race", "*", "*_tel.json"))]
    print(f"{len(races)} races with telemetry, {workers} workers", flush=True)
    laps, weather, track, log = [], [], [], []
    t_start = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(parse_race, y, r): (y, r) for y, r in races}
        for k, f in enumerate(as_completed(futs), 1):
            y, r = futs[f]
            try:
                res = f.result()
            except Exception as e:  # keep going, report at the end
                print(f"[{k}/{len(races)}] {y} {r} ERROR {e!r}", flush=True)
                log.append(dict(year=y, race=r, error=repr(e)))
                continue
            laps.append(res.pop("laps")); weather.append(res.pop("weather")); track.append(res.pop("track_status"))
            log.append(res)
            print(f"[{k}/{len(races)}] {y} {r}: files={res['files']} rows={res['rows']:,} "
                  f"laps_without_start={res['laps_without_start']} t0={res['has_t0']} "
                  f"({time.time() - t_start:.0f}s)", flush=True)
    for name, parts in [("laps", laps), ("weather", weather), ("track_status", track)]:
        df = pd.concat([p for p in parts if len(p)], ignore_index=True)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str).replace({"None": None, "nan": None})
        df.to_parquet(os.path.join(OUT, f"{name}.parquet"), index=False)
        print(f"{name}.parquet: {len(df):,} rows", flush=True)
    pd.DataFrame(log).to_csv(os.path.join(OUT, "parse_log.csv"), index=False, encoding="utf-8-sig")
    print("ALL FINISHED", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)

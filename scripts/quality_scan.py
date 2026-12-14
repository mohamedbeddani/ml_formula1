"""Data-quality scan of the parsed telemetry (all races, one race at a time).
Counts every kind of problem the cleaning stage must handle and writes processed/quality_report.csv
(one row per race) plus a printed summary."""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
P = os.path.join(ROOT, "processed")


def windows(ts, codes):
    """[start, end) session-time windows where track status is one of `codes`."""
    out, start = [], None
    for t, s in zip(ts.session_time, ts.status.astype(str)):
        if s in codes and start is None:
            start = t
        elif s not in codes and start is not None:
            out.append((start, t)); start = None
    if start is not None:
        out.append((start, np.inf))
    return out


def in_windows(t, wins):
    m = np.zeros(len(t), dtype=bool)
    for a, b in wins:
        m |= (t >= a) & (t < b)
    return m


def scan(path):
    df = pd.read_parquet(path, columns=["year", "race", "driver", "lap", "session_time", "t_lap", "speed", "rpm",
                                        "throttle", "gear", "distance", "z", "acc_x", "acc_y", "dist_ahead"])
    year, race = int(df.year.iloc[0]), str(df.race.iloc[0])
    ts = TS[(TS.year == year) & (TS.race == race)].sort_values("session_time")
    lp = LAPS[(LAPS.year == year) & (LAPS.race == race)]
    n = len(df)
    st = df.session_time.to_numpy()
    red = in_windows(st, windows(ts, {"5"}))
    sc = in_windows(st, windows(ts, {"4", "6", "7"}))
    yel = in_windows(st, windows(ts, {"2"}))
    parked = (df.speed == 0) & (df.rpm == 0)
    # pit laps: in-lap and out-lap of every stop
    pk = pd.concat([lp[lp.pin.notna()], lp[lp.pout.notna()]])
    pit_index = pd.MultiIndex.from_arrays([pk.driver.astype(str), pk.lap.astype(int)])
    pit = pd.MultiIndex.from_arrays([df.driver.astype(str), df.lap.astype(int)]).isin(pit_index)
    # timing
    df = df.sort_values(["driver", "session_time"])
    dt = df.groupby("driver", observed=True).session_time.diff()
    # frozen speed >= 3 s at >= 100 km/h (sensor dead, last value repeated)
    same = df.speed.eq(df.groupby("driver", observed=True).speed.shift())
    run_id = (~same).cumsum()
    g = df.groupby(run_id).session_time
    run_len = g.transform("max") - g.transform("min")
    frozen = same & (run_len >= 3) & (df.speed >= 100)
    zmed = df.z.median()
    lap_len = lp.groupby("driver").lap.max()
    r = dict(
        year=year, race=race, rows=n,
        red_flag_rows=int(red.sum()), sc_vsc_rows=int(sc.sum()), yellow_rows=int(yel.sum()),
        parked_rows=int(parked.sum()), parked_in_red=int((parked & red).sum()),
        pit_lap_rows=int(pit.sum()),
        throttle_gt100=int((df.throttle > 100).sum()), throttle_max=float(df.throttle.max()),
        gear_gt8=int((df.gear > 8).sum()),
        gear0_moving=int(((df.gear == 0) & (df.speed > 50)).sum()),
        speed_gt360=int((df.speed > 360).sum()),
        rpm_gt13500=int((df.rpm > 13500).sum()),
        distance_negative=int((df.distance < 0).sum()),
        z_outlier=int(((df.z - zmed).abs() > 30).sum()),
        acc_x_gt60=int((df.acc_x.abs() > 60).sum()), acc_y_gt60=int((df.acc_y.abs() > 60).sum()),
        acc_missing=int(df.acc_y.isna().sum()),
        dist_ahead_gt10km=int((df.dist_ahead > 10000).sum()),
        dup_timestamp=int((dt == 0).sum()), gap_gt1s=int((dt > 1).sum()),
        dt_median=float(dt.median()), session_time_missing=int(df.session_time.isna().sum()),
        frozen_speed_rows=int(frozen.sum()),
    )
    return r


def init(ts, laps):
    global TS, LAPS
    TS, LAPS = ts, laps


if __name__ == "__main__":
    ts = pd.read_parquet(os.path.join(P, "track_status.parquet"))
    laps = pd.read_parquet(os.path.join(P, "laps.parquet"), columns=["year", "race", "driver", "lap", "pin", "pout"])
    files = sorted(glob.glob(os.path.join(P, "telemetry", "*", "*.parquet")))
    with ProcessPoolExecutor(3, initializer=init, initargs=(ts, laps)) as ex:
        rows = list(ex.map(scan, files))
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(P, "quality_report.csv"), index=False, encoding="utf-8-sig")
    tot = rep.drop(columns=["year", "race", "throttle_max", "dt_median"]).sum()
    N = tot["rows"]
    print(f"TOTAL ROWS {N:,}")
    for k, v in tot.items():
        if k != "rows":
            print(f"  {k:22s} {int(v):>12,}  ({v / N:7.3%})")
    print("throttle max values seen:", sorted(rep.throttle_max.unique())[-5:])
    print("median sampling interval (s):", round(rep.dt_median.median(), 3))
    print("\nper year (% of rows):")
    g = rep.groupby("year")[["rows", "red_flag_rows", "sc_vsc_rows", "parked_rows", "pit_lap_rows",
                              "throttle_gt100", "acc_y_gt60", "frozen_speed_rows"]].sum()
    for c in g.columns[1:]:
        g[c] = (g[c] / g.rows * 100).round(2)
    print(g.to_string())

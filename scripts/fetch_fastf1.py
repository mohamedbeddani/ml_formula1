"""Download FastF1 timing data (2018+ race & sprint sessions): lap/sector times, weather,
and car telemetry of each session's fastest lap. Resumable: one parquet set per session."""
import os
import sys
import time
import traceback
import logging

import pandas as pd
import fastf1

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE = os.path.join(ROOT, "raw", "fastf1_cache")
OUT = os.path.join(ROOT, "raw", "fastf1_out")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
fastf1.Cache.enable_cache(CACHE)
fastf1.set_log_level(logging.WARNING)

FIRST, LAST = 2018, int(sys.argv[1]) if len(sys.argv) > 1 else 2026
SESSIONS = ["R", "S"]  # race and sprint


def td_to_s(df):
    for c in df.columns:
        if pd.api.types.is_timedelta64_dtype(df[c]):
            df[c + "_s"] = df[c].dt.total_seconds()
            df.drop(columns=c, inplace=True)
    return df


def process(year, rnd, name, ident):
    tag = f"{year}_{rnd:02d}_{ident}"
    done = os.path.join(OUT, tag + ".done")
    if os.path.exists(done):
        return "skip"
    s = fastf1.get_session(year, rnd, ident)
    s.load(laps=True, telemetry=True, weather=True, messages=False)
    meta = dict(year=year, round=rnd, event_name=name, session=s.name)

    laps = pd.DataFrame(s.laps).copy()
    if laps.empty:
        raise RuntimeError("no lap data")
    laps = td_to_s(laps)
    for k, v in reversed(list(meta.items())):
        laps.insert(0, k, v)
    laps.to_parquet(os.path.join(OUT, tag + "_laps.parquet"), index=False)

    w = s.weather_data
    if w is not None and len(w):
        w = td_to_s(w.copy())
        for k, v in reversed(list(meta.items())):
            w.insert(0, k, v)
        w.to_parquet(os.path.join(OUT, tag + "_weather.parquet"), index=False)

    fl = s.laps.pick_fastest()
    if fl is not None and not (hasattr(fl, "empty") and fl.empty):
        cd = fl.get_car_data()
        cd = td_to_s(pd.DataFrame(cd).copy())
        for k, v in reversed(list(dict(meta, driver=fl["Driver"], team=fl["Team"],
                                         lap_number=fl["LapNumber"],
                                         lap_time_s=fl["LapTime"].total_seconds()).items())):
            cd.insert(0, k, v)
        cd.to_parquet(os.path.join(OUT, tag + "_telemetry.parquet"), index=False)
    open(done, "w").close()
    return "ok"


def main():
    log = open(os.path.join(OUT, "_log.txt"), "a", encoding="utf-8")
    now = pd.Timestamp.utcnow().tz_localize(None)
    for year in range(FIRST, LAST + 1):
        sched = fastf1.get_event_schedule(year, include_testing=False)
        for _, ev in sched.iterrows():
            for ident in SESSIONS:
                # only sessions that exist and have happened
                names = [ev.get(f"Session{i}") for i in range(1, 6)]
                want = "Race" if ident == "R" else "Sprint"
                if want not in names:
                    continue
                idx = names.index(want) + 1
                sd = ev.get(f"Session{idx}DateUtc")
                if pd.isna(sd) or pd.Timestamp(sd) > now - pd.Timedelta(hours=6):
                    continue
                for attempt in range(3):
                    try:
                        r = process(year, int(ev.RoundNumber), ev.EventName, ident)
                        print(year, ev.RoundNumber, ident, r, flush=True)
                        log.write(f"{year} {ev.RoundNumber} {ident} {r}\n")
                        break
                    except Exception as ex:
                        msg = f"{year} {ev.RoundNumber} {ident} ERROR attempt {attempt+1}: {ex!r}"
                        print(msg, flush=True)
                        log.write(msg + "\n")
                        if "RateLimit" in type(ex).__name__ or "rate" in str(ex).lower():
                            time.sleep(600)
                        else:
                            time.sleep(15)
                log.flush()


if __name__ == "__main__":
    main()

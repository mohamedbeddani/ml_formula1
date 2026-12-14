"""Combine all downloaded sources into formula1_historical_data.xlsx (one sheet per category)."""
import glob
import json
import os
import re

import pandas as pd

import dump_loader as L

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
API = os.path.join(ROOT, "raw", "jolpica_api")
OF1 = os.path.join(ROOT, "raw", "openf1")
XLSX = os.path.join(ROOT, "formula1_historical_data.xlsx")
EXCEL_MAX = 1_048_575

T = L.load()
e = T["e"]
CTX = ["year", "round", "raceName", "race_date", "circuitId", "session_type", "driverId", "code", "forename",
       "surname", "constructorId", "constructorName", "number"]


def norm_time(s):
    """API 'm:ss.fff' / 'ss.fff' / 'h:mm:ss.fff' -> dump style 'HH:MM:SS.fff' (format only, value unchanged)."""
    if s is None or (isinstance(s, float) and pd.isna(s)) or s == "":
        return None
    parts = str(s).split(":")
    parts = ["0"] * (3 - len(parts)) + parts
    h, m, sec = parts
    ip, _, fp = sec.partition(".")
    return f"{int(h):02d}:{int(m):02d}:{int(ip):02d}" + (f".{fp}" if fp else "")


def ms_to_time(ms):
    if ms is None or pd.isna(ms):
        return None
    ms = int(ms)
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, f = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{f:03d}"


# ---------------------------------------------------------------- reference tables
seasons = T["sea"].merge(L.rd("championshipsystem")[["id", "name"]].rename(
    columns={"id": "championship_system_id", "name": "championship_system"}), on="championship_system_id",
    how="left")[["year", "championship_system", "season_url"]].sort_values("year")

circuits = T["circ"][["circuitId", "circuitName", "circuit_locality", "circuit_country", "country_code",
                      "latitude", "longitude", "altitude", "circuit_url"]].sort_values("circuitId")

rnd = T["rnd"]
races = rnd[["year", "round", "race_number", "raceName", "race_date", "circuitId", "circuitName",
             "is_cancelled", "race_url"]].sort_values(["year", "race_date"])

ses = T["ses"].merge(rnd[["round_pk", "year", "round", "raceName"]], left_on="round_id", right_on="round_pk")
sessions = ses[["year", "round", "raceName", "session_type", "session_number", "session_timestamp",
                "session_timezone", "scheduled_laps", "completed_laps", "completed_distance", "has_time_data",
                "session_cancelled"]].sort_values(["year", "round", "session_number"])

drivers = T["drv"][["driverId", "code", "permanentNumber", "forename", "surname", "date_of_birth",
                    "driver_nationality", "driver_country_code", "driver_url"]].sort_values("driverId")
constructors = T["team"][["constructorId", "constructorName", "constructor_nationality",
                          "constructor_country_code", "primary_color", "constructor_url"]].sort_values(
    "constructorId")

# ---------------------------------------------------------------- laps (dump)
lap = L.rd("lap").rename(columns={"id": "lap_pk"})
best = lap[lap.is_entry_fastest_lap == "t"][["session_entry_id", "number", "time", "average_speed"]].rename(
    columns={"number": "fastest_lap_number", "time": "fastest_lap_time", "average_speed": "fastest_lap_avg_speed"})
best = best.drop_duplicates("session_entry_id")

ENTRY_COLS = ["grid", "position", "points", "laps_completed", "time", "detail", "status", "is_classified",
              "is_eligible_for_points", "fastest_lap_rank"]


def results_for(types):
    x = e[e.session_type.isin(types)].merge(best, left_on="se_pk", right_on="session_entry_id", how="left")
    x = x[CTX + ENTRY_COLS + ["fastest_lap_number", "fastest_lap_time", "fastest_lap_avg_speed",
                              "driver_of_the_day_percentage", "driver_of_the_day_winner"]]
    x = x.rename(columns={"detail": "status_text", "status": "status_code", "time": "race_time"})
    x["source"] = "Jolpica-F1 dump"
    return x


race_results = results_for(["R"])
sprint_results = results_for(["SR"])


def quali_for(types, chain):
    x = e[e.session_type.isin(types)].merge(best, left_on="se_pk", right_on="session_entry_id", how="left")
    keys = [c for c in CTX if c != "session_type"]
    x["number"] = x["number"].astype("Int64")
    x["_k"] = x.groupby(keys, dropna=False, sort=False).ngroup()
    kdf = x.drop_duplicates("_k").set_index("_k")[keys]
    t = x.pivot_table(index="_k", columns="session_type", values="fastest_lap_time", aggfunc="first")
    p = x.pivot_table(index="_k", columns="session_type", values="position", aggfunc="first")
    p = p.reindex(index=kdf.index)
    t = t.reindex(index=kdf.index)
    t = t.reindex(columns=types)
    p = p.reindex(columns=types)
    pos = pd.Series(pd.NA, index=p.index, dtype="Float64")
    for c in chain:  # overall position = position in the furthest session reached
        pos = pos.fillna(p[c].astype("Float64"))
    out = t.copy()
    out.columns = [f"{c}_time" for c in out.columns]
    for c in types:
        out[f"{c}_session_position"] = p[c]
    out.insert(0, "position", pos)
    out = kdf.join(out).reset_index(drop=True)
    time_cols = [f"{c}_time" for c in types]
    pos_cols = [f"{c}_session_position" for c in types]
    out = out[out[time_cols + pos_cols].notna().any(axis=1)]
    out["source"] = "Jolpica-F1 dump"
    return out.sort_values(["year", "round", "position"])


qualifying = quali_for(["Q1", "Q2", "Q3", "QB", "QO", "QA"], ["Q3", "Q2", "Q1", "QB", "QA", "QO"])
sprint_qualifying = quali_for(["SQ1", "SQ2", "SQ3"], ["SQ3", "SQ2", "SQ1"])

laps = lap[lap.number.notna()].merge(e, left_on="session_entry_id", right_on="se_pk", how="left")
laps = laps.rename(columns={"number_x": "lap", "position_x": "lap_position", "time_x": "lap_time",
                            "number_y": "number"})
laps = laps[CTX + ["lap", "lap_position", "lap_time", "average_speed", "is_deleted", "is_entry_fastest_lap"]]
laps["source"] = "Jolpica-F1 dump"

pit = L.rd("pitstop").merge(lap[["lap_pk", "number"]].rename(columns={"number": "lap"}), left_on="lap_id",
                            right_on="lap_pk", how="left")
pit = pit.merge(e, left_on="session_entry_id", right_on="se_pk", how="left", suffixes=("", "_e"))
pit_stops = pit[CTX[:-1] + ["number_e", "number", "lap", "local_timestamp", "duration"]].rename(
    columns={"number_e": "car_number", "number": "stop"})
pit_stops["source"] = "Jolpica-F1 dump"

# ---------------------------------------------------------------- standings (dump)
ses_types = T["ses"][["session_pk", "session_type"]]


def standings(name, idcol, merge_df, merge_key, cols):
    s = L.rd(name).merge(ses_types, left_on="session_id", right_on="session_pk", how="left")
    last = s.groupby(["year", "round_number"]).session_number.transform("max")
    s = s[s.session_number == last]
    s = s.merge(rnd[["round_pk", "raceName"]], left_on="round_id", right_on="round_pk", how="left")
    s = s.merge(merge_df, left_on=idcol, right_on=merge_key, how="left")
    s = s.rename(columns={"round_number": "round", "session_type": "after_session"})
    s["source"] = "Jolpica-F1 dump"
    return s[["year", "round", "raceName", "after_session"] + cols +
             ["position", "points", "win_count", "highest_finish", "is_eligible", "adjustment_type", "source"]]


driver_standings = standings("driverchampionship", "driver_id", T["drv"], "driver_pk",
                             ["driverId", "code", "forename", "surname"])
constructor_standings = standings("teamchampionship", "team_id", T["team"], "team_pk",
                                  ["constructorId", "constructorName"])
# raceName is missing where round_id is null in the dump -> fill from rounds table by (year, round)
rn = rnd.dropna(subset=["round"]).drop_duplicates(["year", "round"]).set_index(["year", "round"])["raceName"]
for df in (driver_standings, constructor_standings):
    m = df.raceName.isna()
    df.loc[m, "raceName"] = [rn.get((y, r)) for y, r in zip(df.loc[m, "year"], df.loc[m, "round"])]

# ---------------------------------------------------------------- Jolpica API top-up (rounds after the dump)
dump_rounds = set(zip(race_results.year, race_results["round"]))


def api_pages(prefix):
    files = sorted(glob.glob(os.path.join(API, prefix + "_o*.json")),
                   key=lambda f: int(re.search(r"_o(\d+)\.json$", f).group(1)))
    return [json.load(open(f, encoding="utf-8")) for f in files]


def drv_cols(d):
    return dict(driverId=d["driverId"], code=d.get("code"), forename=d.get("givenName"), surname=d.get("familyName"))


top = {k: [] for k in ["R", "SR", "Q", "laps", "pit", "ds", "cs"]}
for f in glob.glob(os.path.join(API, "*_results_o0.json")):
    y, r = map(int, os.path.basename(f).split("_")[:2])
    if (y, r) in dump_rounds:
        continue
    for ep, key, res_key in [("results", "R", "Results"), ("sprint", "SR", "SprintResults"),
                             ("qualifying", "Q", "QualifyingResults")]:
        for pg in api_pages(f"{y}_{r}_{ep}"):
            for race in pg["MRData"]["RaceTable"]["Races"]:
                base = dict(year=y, round=r, raceName=race["raceName"], race_date=race["date"],
                            circuitId=race["Circuit"]["circuitId"])
                for it in race.get(res_key, []):
                    row = dict(base, **drv_cols(it["Driver"]), constructorId=it["Constructor"]["constructorId"],
                               constructorName=it["Constructor"]["name"], number=it.get("number"),
                               position=it.get("position"))
                    if key == "Q":
                        row.update(Q1_time=norm_time(it.get("Q1")), Q2_time=norm_time(it.get("Q2")),
                                   Q3_time=norm_time(it.get("Q3")))
                    else:
                        fl = it.get("FastestLap", {})
                        row.update(session_type=key, grid=it.get("grid"), points=it.get("points"),
                                   laps_completed=it.get("laps"),
                                   race_time=ms_to_time(it.get("Time", {}).get("millis")),
                                   status_text=it.get("status"), position_text=it.get("positionText"),
                                   fastest_lap_rank=fl.get("rank"), fastest_lap_number=fl.get("lap"),
                                   fastest_lap_time=norm_time(fl.get("Time", {}).get("time")))
                    row["source"] = "Jolpica-F1 API"
                    top[key].append(row)
    ids = {}
    for pg in api_pages(f"{y}_{r}_results"):
        for race in pg["MRData"]["RaceTable"]["Races"]:
            for it in race["Results"]:
                ids[it["Driver"]["driverId"]] = (it["Driver"], it["Constructor"], it["number"])
    for pg in api_pages(f"{y}_{r}_laps"):
        for race in pg["MRData"]["RaceTable"]["Races"]:
            for lp in race["Laps"]:
                for tm in lp["Timings"]:
                    d, c, n = ids.get(tm["driverId"], ({"driverId": tm["driverId"]}, {}, None))
                    top["laps"].append(dict(year=y, round=r, raceName=race["raceName"], race_date=race["date"],
                                            circuitId=race["Circuit"]["circuitId"], session_type="R",
                                            **drv_cols(d), constructorId=c.get("constructorId"),
                                            constructorName=c.get("name"), number=n, lap=int(lp["number"]),
                                            lap_position=tm.get("position"), lap_time=norm_time(tm.get("time")),
                                            source="Jolpica-F1 API"))
    for pg in api_pages(f"{y}_{r}_pitstops"):
        for race in pg["MRData"]["RaceTable"]["Races"]:
            for ps in race.get("PitStops", []):
                d, c, n = ids.get(ps["driverId"], ({"driverId": ps["driverId"]}, {}, None))
                top["pit"].append(dict(year=y, round=r, raceName=race["raceName"], race_date=race["date"],
                                       circuitId=race["Circuit"]["circuitId"], session_type="R", **drv_cols(d),
                                       constructorId=c.get("constructorId"), constructorName=c.get("name"),
                                       car_number=n, stop=int(ps["stop"]), lap=int(ps["lap"]),
                                       local_timestamp=ps.get("time"), duration=norm_time(ps.get("duration")),
                                       source="Jolpica-F1 API"))
    for ep, key in [("driverstandings", "ds"), ("constructorstandings", "cs")]:
        for pg in api_pages(f"{y}_{r}_{ep}"):
            for sl in pg["MRData"]["StandingsTable"]["StandingsLists"]:
                lst = sl.get("DriverStandings") or sl.get("ConstructorStandings") or []
                for it in lst:
                    row = dict(year=y, round=r, raceName=rn.get((y, r)), after_session="R",
                               position=it.get("position"), points=it.get("points"), win_count=it.get("wins"),
                               source="Jolpica-F1 API")
                    if key == "ds":
                        row.update(**drv_cols(it["Driver"]))
                    else:
                        row.update(constructorId=it["Constructor"]["constructorId"],
                                   constructorName=it["Constructor"]["name"])
                    top[key].append(row)


def add(df, rows):
    if not rows:
        return df
    t = pd.DataFrame(rows)
    for c in ["position", "grid", "points", "laps_completed", "lap_position", "win_count", "number",
              "car_number", "fastest_lap_rank", "fastest_lap_number"]:
        if c in t.columns:
            t[c] = pd.to_numeric(t[c], errors="coerce")
    return pd.concat([df, t], ignore_index=True)


race_results = add(race_results, top["R"])
sprint_results = add(sprint_results, top["SR"])
qualifying = add(qualifying, top["Q"])
laps = add(laps, top["laps"])
pit_stops = add(pit_stops, top["pit"])
driver_standings = add(driver_standings, top["ds"])
constructor_standings = add(constructor_standings, top["cs"])

# ---------------------------------------------------------------- OpenF1 (2023+)
of_laps, of_weather, of_tel = [], [], []
for y in range(2023, 2100):
    sf = os.path.join(OF1, f"sessions_{y}.json")
    if not os.path.exists(sf):
        continue
    meetings = {m["meeting_key"]: m for m in json.load(open(os.path.join(OF1, f"meetings_{y}.json"),
                                                            encoding="utf-8"))}
    for s in json.load(open(sf, encoding="utf-8")):
        d = os.path.join(OF1, str(s["session_key"]))
        if not os.path.exists(os.path.join(d, "laps.json")):
            continue
        meta = dict(year=y, meeting_name=meetings.get(s["meeting_key"], {}).get("meeting_name"),
                    location=s["location"], country=s["country_name"], session_name=s["session_name"],
                    session_key=s["session_key"], session_date_start=s["date_start"])
        drv = {x["driver_number"]: x for x in json.load(open(os.path.join(d, "drivers.json"), encoding="utf-8"))}

        def dinfo(n):
            x = drv.get(n, {})
            return dict(driver_number=n, driver_code=x.get("name_acronym"), driver_name=x.get("full_name"),
                        team_name=x.get("team_name"))

        for lp in json.load(open(os.path.join(d, "laps.json"), encoding="utf-8")):
            row = dict(meta, **dinfo(lp["driver_number"]))
            for k, v in lp.items():
                if k in ("driver_number", "session_key", "meeting_key"):
                    continue
                row[k] = json.dumps(v) if isinstance(v, list) else v
            of_laps.append(row)
        wf = os.path.join(d, "weather.json")
        if os.path.exists(wf):
            for w in json.load(open(wf, encoding="utf-8")):
                of_weather.append(dict(meta, **{k: v for k, v in w.items() if k not in ("session_key", "meeting_key")}))
        cf = os.path.join(d, "car_data_fastest_lap.json")
        if os.path.exists(cf):
            fl = json.load(open(os.path.join(d, "fastest_lap.json"), encoding="utf-8"))
            for c in json.load(open(cf, encoding="utf-8")):
                of_tel.append(dict(meta, **dinfo(c["driver_number"]), lap_number=fl["lap_number"],
                                   lap_duration=fl["lap_duration"],
                                   **{k: v for k, v in c.items()
                                      if k not in ("session_key", "meeting_key", "driver_number")}))
sector_times = pd.DataFrame(of_laps)
if len(sector_times):
    sector_times["source"] = "OpenF1"
weather = pd.DataFrame(of_weather)
if len(weather):
    weather["source"] = "OpenF1"
telemetry = pd.DataFrame(of_tel)
if len(telemetry):
    telemetry["source"] = "OpenF1 (car_data, fastest lap of each race/sprint)"

# ---------------------------------------------------------------- export
sheets = {
    "Seasons": seasons, "Circuits": circuits, "Races": races, "Sessions": sessions, "Drivers": drivers,
    "Constructors": constructors, "Race_Results": race_results, "Sprint_Results": sprint_results,
    "Qualifying": qualifying, "Sprint_Qualifying": sprint_qualifying, "Lap_Times": laps,
    "Sector_Times": sector_times, "Pit_Stops": pit_stops, "Telemetry": telemetry, "Weather": weather,
    "Driver_Standings": driver_standings, "Constructor_Standings": constructor_standings,
}
SORT = {"Race_Results": ["year", "round", "position"], "Sprint_Results": ["year", "round", "position"],
        "Lap_Times": ["year", "round", "session_type", "driverId", "lap"],
        "Pit_Stops": ["year", "round", "driverId", "stop"],
        "Driver_Standings": ["year", "round", "position"], "Constructor_Standings": ["year", "round", "position"],
        "Sector_Times": ["year", "session_date_start", "driver_number", "lap_number"],
        "Weather": ["year", "session_date_start", "date"], "Telemetry": ["year", "session_date_start", "date"]}
counts = {}
for name, df in list(sheets.items()):
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if name in SORT and len(df):
        df = df.sort_values(SORT[name], kind="stable", na_position="last").reset_index(drop=True)
    for c in df.columns:  # tz-aware datetimes are not supported by Excel
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_localize(None)
    assert len(df) <= EXCEL_MAX, (name, len(df))
    sheets[name] = df
    counts[name] = (len(df), before - len(df))
    print(f"{name:24s} {len(df):>9,d} rows  ({before - len(df)} exact duplicates removed)", flush=True)

notes = pd.DataFrame([
    ("Jolpica-F1 database dump (CSV)", "https://api.jolpi.ca/data/dumps/download/delayed/?dump_type=csv",
     "1950 → 2026 US GP: seasons, circuits, races, sessions, drivers, constructors, results, sprint, qualifying, "
     "lap times (race/practice/qualifying), pit stops, standings"),
    ("Jolpica-F1 API (Ergast-compatible)", "https://api.jolpi.ca/ergast/f1/",
     "2026 rounds newer than the dump (Mexico City GP, São Paulo/Brazilian GP)"),
    ("OpenF1 API", "https://api.openf1.org/v1/",
     "2023+ race/sprint/qualifying sessions: sector times & speed traps, weather, car telemetry of the fastest lap"),
    ("NOTE Qualifying", "",
     "Q1/Q2/Q3 = knockout sessions (2006+). QB = single best-time qualifying, QO = one-shot, QA = aggregate "
     "(pre-2006 formats; the Ergast API shows these under 'Q1'). 'position' = overall qualifying position."),
    ("NOTE Lap_Times", "", "Includes race (R), sprint (SR), practice (FP1-3) and qualifying laps where available; "
     "race lap times exist from 1996 onwards. Times kept in original HH:MM:SS.fff text form."),
    ("NOTE Standings", "", "Championship standings after the last session of each round (official post-round "
     "table); adjustment_type 101 rows are official championship adjustments (e.g. exclusions)."),
    ("NOTE Telemetry/Sector/Weather", "",
     "FastF1 timing data now requires a personal F1 account login, so these come from OpenF1 (2023+ only). "
     "Telemetry = full car_data samples (speed, throttle, brake, RPM, gear, DRS) of the fastest lap of every "
     "race and sprint; full all-driver telemetry would exceed Excel's 1,048,576-row sheet limit many times over."),
    ("NOTE Missing values", "", "Blank cells mean the source has no value; nothing was imputed."),
], columns=["source", "url", "coverage"])
summary = pd.DataFrame([(k, v[0], v[1]) for k, v in counts.items()],
                       columns=["worksheet", "records", "exact_duplicates_removed"])

with pd.ExcelWriter(XLSX, engine="xlsxwriter") as xw:
    summary.to_excel(xw, sheet_name="README", index=False, startrow=0)
    notes.to_excel(xw, sheet_name="README", index=False, startrow=len(summary) + 3)
    for name, df in sheets.items():
        df.to_excel(xw, sheet_name=name, index=False)
        xw.sheets[name].freeze_panes(1, 0)
print("written", XLSX)

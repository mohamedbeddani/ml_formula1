"""Stage 4a - Event catalog: turn race-control messages (2018-2026 races) into incident events with a
severity level, one row per car involved.

    level 1 = moment of danger   (off track and continued, forced off the track)
    level 2 = loss of control    (spun and continued, contact / collision)
    level 3 = crash              (car stopped on track after an incident, or retired with
                                  Accident / Collision / Spun off / Collision damage)

Excluded on purpose (not a loss of control): track limits, leaving the track and gaining an
advantage, pit-lane / unsafe release, false start, flag or safety-car infringements, penalties.
Output: processed/events.parquet and processed/events.csv
"""
import glob
import json
import os
import re

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TI = os.path.join(ROOT, "raw", "tracinginsights")
OUT = os.path.join(ROOT, "processed")
os.makedirs(OUT, exist_ok=True)

EXCLUDE = re.compile(r"TRACK LIMITS|GAINING AN ADVANTAGE|PIT LANE|PIT ENTRY|PIT EXIT|UNSAFE RELEASE|SPEEDING|"
                     r"FALSE START|INFRINGEMENT|FAILING TO FOLLOW|TIME PENALTY|DRIVE THROUGH|STOP/GO|"
                     r"UNSAFE CONDITION|WEAVING|IMPEDING|MORE THAN ONE CHANGE|BLUE FLAG")
RULES = [  # (level, type, pattern) - first match wins
    (3, "stopped", re.compile(r"^CAR \d+ \([A-Z]{3}\) STOPPED (AT|ON) TURN")),
    (2, "spin", re.compile(r"SPUN")),
    (2, "collision", re.compile(r"CAUSING A COLLISION|COLLISION")),
    (1, "off_track", re.compile(r"OFF TRACK AND CONTINUED|LEFT THE TRACK")),
    (1, "forced_off", re.compile(r"FORCING ANOTHER DRIVER OFF THE TRACK")),
]
CAR = re.compile(r"(\d+) \(([A-Z]{3})\)")
TURN = re.compile(r"TURN (\d+)")
CRASH_STATUS = {"Accident", "Collision", "Spun off", "Collision damage", "Fatal accident"}
# telemetry signatures of a crash: sudden stop from speed, or sensors cut off at speed
CRASH_SIGNATURE = {"abrupt_stop", "data_cut_at_speed"}
# retirement reasons that can be damage caused by an incident shortly before
DAMAGE_STATUS = {"Suspension", "Damage", "Wheel", "Puncture", "Tyre", "Front wing", "Rear wing", "Steering",
                 "Debris", "Undertray", "Radiator", "Brake duct", "Broken wing"}


def parse_messages():
    rows = []
    for f in glob.glob(os.path.join(TI, "*", "*", "Race", "rcm.json")):
        year = int(f.split(os.sep)[-4])
        race = f.split(os.sep)[-3]
        r = json.load(open(f, encoding="utf-8"))
        for i, msg in enumerate(r["msg"]):
            if EXCLUDE.search(msg):
                continue
            for level, typ, pat in RULES:
                if pat.search(msg):
                    turn = TURN.search(msg)
                    for num, code in CAR.findall(msg):
                        rows.append(dict(year=year, race=race, lap=r["lap"][i], msg_time=r["time"][i],
                                         car_number=int(num), driver=code, level=level, type=typ,
                                         turn=int(turn.group(1)) if turn else None, message=msg,
                                         source="race_control"))
                    break
    return pd.DataFrame(rows)


def dedupe(ev):
    """The same incident is reported several times (NOTED, UNDER INVESTIGATION, REVIEWED...).
    Keep one row per (race, car, type, turn) when the messages are within 3 laps of each other."""
    ev = ev.sort_values(["year", "race", "car_number", "type", "msg_time"]).reset_index(drop=True)
    keep, last = [], {}
    for i, row in ev.iterrows():
        k = (row.year, row.race, row.car_number, row.type, row.turn)
        if k in last and row.lap - last[k] <= 3:
            continue
        # a stewards' decision ("FIA STEWARDS: ... REVIEWED / PENALTY") can come many laps later;
        # it is never a new incident if the same car/type/turn was already reported in this race
        if k in last and str(row.message).startswith("FIA STEWARDS"):
            continue
        last[k] = row.lap
        keep.append(i)
    out = ev.loc[keep]
    # if a car got both "collision" and "stopped" in the same incident, keep the most severe
    out = out.sort_values("level", ascending=False).drop_duplicates(
        ["year", "race", "car_number", "lap", "turn"]).sort_values(["year", "race", "msg_time"])
    return out.reset_index(drop=True), len(ev) - len(out)


ALIASES = {(2026, "Bahrain Grand Prix in Malaysia"): "Bahrain Grand Prix",   # Jolpica name -> folder name
           (2026, "Brazilian Grand Prix"): "São Paulo Grand Prix"}
NOT_STARTED = {"Did not start", "Withdrew", "Disqualified", "Did not qualify", "Excluded"}


def official_results():
    """Official race results (Jolpica) for 2018+ to confirm crashes / retirements."""
    r = pd.read_excel(os.path.join(ROOT, "formula1_historical_data.xlsx"), sheet_name="Race_Results")
    r = r[r.year >= 2018][["year", "raceName", "code", "number", "status_text", "laps_completed"]].copy()
    r["raceName"] = [ALIASES.get((y, n), n) for y, n in zip(r.year, r.raceName)]
    return r


def classify_stop(year, race, driver):
    """Look at the last telemetry lap of a car that did not finish.
    abrupt_stop  = speed fell from >= 100 km/h to ~0 within 5 s (crash signature)
    pit          = the car went into the pit lane on that lap (retired in the garage)
    gradual_stop = slowed down slowly (typical mechanical failure)"""
    d = os.path.join(TI, str(year), race, "Race", driver)
    laps = [int(f.split("_")[0]) for f in os.listdir(d) if f.endswith("_tel.json")] if os.path.isdir(d) else []
    if not laps:
        return dict(stop_kind="no_telemetry")
    last = max(laps)
    t = json.load(open(os.path.join(d, f"{last}_tel.json"), encoding="utf-8"))["tel"]
    lt = json.load(open(os.path.join(d, "laptimes.json"), encoding="utf-8"))
    info = dict(stop_lap=last)
    if last in lt["lap"]:
        i = lt["lap"].index(last)
        if lt["pin"][i] not in (None, "None"):
            return dict(info, stop_kind="pit")
        lap_start = pd.Timestamp(lt["lSD"][i][:26]) if lt["lSD"][i] not in (None, "None") else None
    else:
        lap_start = None
    sp, tm = t["speed"], t["time"]
    # frozen signal: after a violent impact the sensors die and the last value is repeated
    # (e.g. Grosjean, Bahrain 2020: exactly 145 km/h for 103 s). Real speed is never constant.
    j = len(sp) - 1
    while j > 0 and sp[j - 1] == sp[-1]:
        j -= 1
    if sp[-1] >= 100 and tm[-1] - tm[j] >= 3:
        info.update(stop_lap_time_s=tm[j], peak_speed_5s_before=sp[j],
                    stop_clock=(lap_start + pd.Timedelta(seconds=tm[j])) if lap_start is not None else None)
        return dict(info, stop_kind="data_cut_at_speed")
    # first moment the car is (almost) stopped and never moves again on this lap
    k = None
    for j in range(len(sp) - 1, -1, -1):
        if sp[j] >= 5:
            break
        k = j
    if k is None:
        # never stopped: if the data ends mid-lap at high speed, the sensors were cut by a violent
        # impact (e.g. Grosjean, Bahrain 2020) -> the last sample is the impact moment
        rel = t.get("rel_distance") or [None]
        if sp[-1] >= 100 and rel[-1] is not None and rel[-1] < 0.95:
            info.update(stop_lap_time_s=tm[-1], peak_speed_5s_before=sp[-1],
                        stop_clock=(lap_start + pd.Timedelta(seconds=tm[-1])) if lap_start is not None else None)
            return dict(info, stop_kind="data_cut_at_speed")
        return dict(info, stop_kind="still_moving")
    if k == 0:
        return dict(info, stop_kind="still_moving")
    before = [s for s, x in zip(sp, tm) if tm[k] - 5 <= x <= tm[k]]
    info.update(stop_lap_time_s=tm[k], peak_speed_5s_before=max(before),
                stop_clock=(lap_start + pd.Timedelta(seconds=tm[k])) if lap_start is not None else None)
    info["stop_kind"] = "abrupt_stop" if max(before) >= 100 else "gradual_stop"
    return info


def main():
    ev = parse_messages()
    n_msgs = len(ev)
    ev, dropped = dedupe(ev)
    print(f"incident messages kept: {n_msgs}  ->  unique events: {len(ev)} ({dropped} duplicate reports merged)")

    res = official_results()
    races = {(y, n) for y, n in zip(res.year, res.raceName)}
    unmatched = sorted({(y, r) for y, r in zip(ev.year, ev.race) if (y, r) not in races})
    if unmatched:
        print("race names not found in official results:", unmatched)
    ev = ev.merge(res.rename(columns={"raceName": "race", "code": "driver"}), on=["year", "race", "driver"],
                  how="left")
    ev["official_status"] = ev.status_text
    ev["finished_race"] = ev.status_text.isin(["Finished", "Lapped"]) | ev.status_text.astype(str).str.startswith("+")

    # a "stopped" car that finished the race was not a crash; a stopped car retired for a mechanical
    # reason is not a crash either -> keep it, but mark it so it can be excluded
    ev["mechanical"] = (ev.type == "stopped") & ev.status_text.notna() & ~ev.status_text.isin(
        CRASH_STATUS | {"Retired", "Did not finish"}) & ~ev.finished_race

    # crashes that race control never described with a message we parse -> add from official results
    crashes = res[res.status_text.isin(CRASH_STATUS)]
    have3 = set(zip(ev[ev.level == 3].year, ev[ev.level == 3].race, ev[ev.level == 3].driver))
    add = []
    for _, c in crashes.iterrows():
        if (c.year, c.raceName, c.code) in have3:
            continue
        add.append(dict(year=c.year, race=c.raceName, lap=int(c.laps_completed) + 1, msg_time=None,
                        car_number=c.number, driver=c.code, level=3, type="retired_crash", turn=None,
                        message=f"official result: {c.status_text}", source="official_result",
                        official_status=c.status_text, finished_race=False, mechanical=False))
    # upgrade: car with a level-2 event that retired with a crash status on that lap -> level 3
    if add:
        add = pd.DataFrame(add)
        m = ev.merge(add[["year", "race", "driver", "lap"]], on=["year", "race", "driver"], suffixes=("", "_ret"))
        m = m[(m.level == 2) & ((m.lap_ret - m.lap).abs() <= 1)]
        up = set(zip(m.year, m.race, m.driver))
        sel = ev.apply(lambda r: (r.year, r.race, r.driver) in up and r.level == 2, axis=1)
        ev.loc[sel, "level"] = 3
        ev.loc[sel, "type"] = ev.loc[sel, "type"] + "_retired"
        add = add[[(y, r, d) not in up for y, r, d in zip(add.year, add.race, add.driver)]]
        ev = pd.concat([ev, add], ignore_index=True)

    # ---- incident followed by a "mechanical" retirement = damage from the incident ------------
    # e.g. Gasly, Miami 2022: collision on lap 40, then officially retired with "Suspension"
    ret_lap = ev.laps_completed + 1
    # a damaged car often limps on for several laps before retiring -> 10-lap window
    dmg = ev.status_text.isin(DAMAGE_STATUS) & (ev.lap >= ret_lap - 10) & (ev.lap <= ret_lap)
    upg = dmg & (ev.level < 3)
    ev.loc[upg, "type"] = ev.loc[upg, "type"] + "_damage_retired"
    ev.loc[upg, "level"] = 3
    # a "stopped" car flagged mechanical is a crash if it was involved in an incident just before
    inc = ev[(ev.level >= 1) & (ev.type != "stopped")][["year", "race", "driver", "lap"]]
    st = ev[ev.mechanical.astype(bool) & ev.status_text.isin(DAMAGE_STATUS)]
    for i, s in st.iterrows():
        prior = inc[(inc.year == s.year) & (inc.race == s.race) & (inc.driver == s.driver) &
                    (inc.lap >= s.lap - 10) & (inc.lap <= s.lap)]
        if len(prior):
            ev.loc[i, "mechanical"] = False
            ev.loc[i, "type"] = "stopped_damage"
    print(f"\nincidents upgraded to level 3 (incident then damage retirement): {int(upg.sum())}")

    # ---- telemetry check of every car that did not finish ------------------------------------
    dnf = res[~(res.status_text.isin(["Finished", "Lapped"]) | res.status_text.astype(str).str.startswith("+")
                | res.status_text.isin(NOT_STARTED))].copy()
    stops = pd.DataFrame([dict(year=r.year, race=r.raceName, driver=r.code, official_status=r.status_text,
                               **classify_stop(r.year, r.raceName, r.code)) for _, r in dnf.iterrows()])
    stops.to_csv(os.path.join(OUT, "retirements_telemetry_check.csv"), index=False, encoding="utf-8-sig")
    print("\nretirements checked with telemetry:")
    print(pd.crosstab(stops.official_status.where(stops.official_status.isin(CRASH_STATUS | {"Retired"}), "mechanical/other"),
                      stops.stop_kind).to_string())

    # attach the exact stop moment to level-3 events of the same car / race
    ev = ev.merge(stops[["year", "race", "driver", "stop_kind", "stop_lap", "stop_clock"]],
                  on=["year", "race", "driver"], how="left")
    ev.loc[ev.level < 3, ["stop_kind", "stop_lap", "stop_clock"]] = None
    # generic "Retired" / "Did not finish" + abrupt stop on track = crash that results do not describe
    have3 = set(zip(ev[ev.level == 3].year, ev[ev.level == 3].race, ev[ev.level == 3].driver))
    new = stops[stops.stop_kind.isin(CRASH_SIGNATURE) & stops.official_status.isin(["Retired", "Did not finish"])]
    new = new[[(y, r, d) not in have3 for y, r, d in zip(new.year, new.race, new.driver)]]
    if len(new):
        # upgrade an existing level-1/2 event of that car to level 3 if it happened on the stop lap
        for _, s in new.iterrows():
            m = (ev.year == s.year) & (ev.race == s.race) & (ev.driver == s.driver) & ((ev.lap - s.stop_lap).abs() <= 1)
            if m.any():
                ev.loc[m, "level"] = 3
                ev.loc[m, "type"] = ev.loc[m, "type"] + "_retired"
                ev.loc[m, ["stop_kind", "stop_lap", "stop_clock"]] = [s.stop_kind, s.stop_lap, s.stop_clock]
            else:
                ev = pd.concat([ev, pd.DataFrame([dict(
                    year=s.year, race=s.race, lap=s.stop_lap, msg_time=None, driver=s.driver, level=3,
                    type=s.stop_kind, message=f"telemetry: {s.stop_kind.replace('_', ' ')}, officially Retired",
                    source="telemetry", official_status=s.official_status, finished_race=False,
                    mechanical=False, stop_kind=s.stop_kind, stop_lap=s.stop_lap, stop_clock=s.stop_clock)])],
                    ignore_index=True)
        print(f"\nlevel-3 crashes found only by telemetry (official status just 'Retired'): {len(new)}")
    # exact impact second known only when the car stopped abruptly on track; a damaged car that drove
    # back to the pits (or rolled to a stop) still had a real incident, but its impact time must come
    # from the race-control message / lap instead
    ev["exact_time_known"] = (ev.level == 3) & ev.stop_kind.isin(CRASH_SIGNATURE)
    # guard: red-flag periods also produce stops; if race control reported the incident more than
    # 5 minutes away from the telemetry stop, the stop is not this incident
    msg_t = pd.to_datetime(ev.msg_time.astype(str).str[:26], errors="coerce")
    far = (msg_t - pd.to_datetime(ev.stop_clock)).abs() > pd.Timedelta(minutes=5)
    ev.loc[far & ev.exact_time_known, "stop_kind"] = "stop_not_matching_message"
    ev.loc[far, "exact_time_known"] = False

    # confidence that the event is a real incident:
    #   high   = described by race control or by an official crash status
    #   medium = found only by telemetry: sudden stop from high speed, officially just "Retired"
    #   low    = found only by telemetry: frozen sensors at speed, officially just "Retired"
    #            (could also be a mechanical stop under a VSC + data dropout)
    ev["confidence"] = "high"
    ev.loc[(ev.source == "telemetry") & (ev.type == "abrupt_stop"), "confidence"] = "medium"
    ev.loc[(ev.source == "telemetry") & (ev.type == "data_cut_at_speed"), "confidence"] = "low"

    ev = ev.drop(columns=["status_text", "laps_completed", "number"], errors="ignore")
    ev = ev.sort_values(["year", "race", "lap", "level"], ascending=[True, True, True, False]).reset_index(drop=True)
    ev.to_parquet(os.path.join(OUT, "events.parquet"), index=False)
    try:
        ev.to_csv(os.path.join(OUT, "events.csv"), index=False, encoding="utf-8-sig")
    except PermissionError:  # file open in Excel
        alt = os.path.join(OUT, f"events_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv")
        ev.to_csv(alt, index=False, encoding="utf-8-sig")
        print(f"\nevents.csv is open in another program -> saved as {os.path.basename(alt)}")

    usable = ev[~ev.mechanical.astype(bool)]
    l3 = usable[usable.level == 3]
    print(f"\nlevel-3 crashes with exact impact second from telemetry: {int(l3.exact_time_known.sum())} of {len(l3)}")
    print("\nevents per level (mechanical stops excluded):")
    print(usable.groupby(["level", "type"]).size().to_string())
    print("\nmechanical 'stopped' events kept but flagged:", int(ev.mechanical.sum()))
    print("\nconfidence of usable events:", usable.confidence.value_counts().to_dict())
    print("\nlevel >= 1 per year:")
    print(usable.pivot_table(index="year", columns="level", values="driver", aggfunc="count", fill_value=0))


if __name__ == "__main__":
    main()

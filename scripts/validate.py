"""Spot-check workbook contents against the live Jolpica API."""
import os
import time

import pandas as pd
import requests

X = os.path.join(os.path.dirname(__file__), "..", "formula1_historical_data.xlsx")
B = "https://api.jolpi.ca/ergast/f1/"


def api(p):
    time.sleep(0.6)
    return requests.get(B + p, params={"limit": 100}, timeout=60).json()["MRData"]


def norm(t):
    if t is None or (isinstance(t, float) and pd.isna(t)):
        return None
    t = str(t)
    parts = t.split(":")
    s = 0.0
    for p in parts:
        s = s * 60 + float(p)
    return round(s, 3)


q = pd.read_excel(X, sheet_name="Qualifying")
r = pd.read_excel(X, sheet_name="Race_Results")
ps = pd.read_excel(X, sheet_name="Pit_Stops")
ds = pd.read_excel(X, sheet_name="Driver_Standings")
cs = pd.read_excel(X, sheet_name="Constructor_Standings")
bad = 0
for y, rd in [(2025, 1), (2012, 5), (2006, 3), (2003, 2), (2026, 20)]:
    a = api(f"{y}/{rd}/qualifying/")["RaceTable"]["Races"][0]["QualifyingResults"]
    w = q[(q.year == y) & (q["round"] == rd)].set_index("driverId")
    for it in a:
        d = it["Driver"]["driverId"]
        row = w.loc[d]
        ok = int(row.position) == int(it["position"]) and all(
            norm(it.get(k)) == norm(row.get(f"{k}_time")) for k in ["Q1", "Q2", "Q3"] if it.get(k))
        if not ok:
            bad += 1
            print("QUALI MISMATCH", y, rd, d, it["position"], row.position, it.get("Q1"), row.get("Q1_time"),
                  row.get("QB_time"), row.get("QO_time"))
    print("quali", y, rd, "checked", len(a))
for y, rd in [(1950, 1), (1988, 5), (2010, 1), (2024, 10), (2026, 19)]:
    a = api(f"{y}/{rd}/results/")["RaceTable"]["Races"][0]["Results"]
    w = r[(r.year == y) & (r["round"] == rd)]
    for it in a:
        m = w[(w.driverId == it["Driver"]["driverId"]) & (w.grid == int(it["grid"]))]
        if len(m) != 1 or float(m.points.iloc[0]) != float(it["points"]) or int(m.laps_completed.iloc[0]) != int(
                it["laps"]):
            bad += 1
            print("RESULT MISMATCH", y, rd, it["Driver"]["driverId"], len(m))
    print("results", y, rd, "api", len(a), "sheet", len(w))
for y, rd in [(2015, 3), (2024, 10)]:
    n = int(api(f"{y}/{rd}/pitstops/")["total"])
    print("pitstops", y, rd, "api", n, "sheet", len(ps[(ps.year == y) & (ps["round"] == rd)]))
    bad += n != len(ps[(ps.year == y) & (ps["round"] == rd)])
for y in [1976, 2008, 2025]:
    a = api(f"{y}/driverStandings/")["StandingsTable"]["StandingsLists"][0]
    rd = int(a["round"])
    w = ds[(ds.year == y) & (ds["round"] == rd)].set_index("driverId")
    for it in a["DriverStandings"][:10]:
        row = w.loc[it["Driver"]["driverId"]]
        if float(row.points) != float(it["points"]) or str(int(row.position)) != it.get("position", ""):
            bad += 1
            print("DS MISMATCH", y, it["Driver"]["driverId"], it.get("position"), row.position, it["points"],
                  row.points)
    a = api(f"{y}/constructorStandings/")["StandingsTable"]["StandingsLists"][0]
    w = cs[(cs.year == y) & (cs["round"] == rd)].set_index("constructorId")
    for it in a["ConstructorStandings"][:5]:
        row = w.loc[it["Constructor"]["constructorId"]]
        if float(row.points) != float(it["points"]):
            bad += 1
            print("CS MISMATCH", y, it["Constructor"]["constructorId"])
    print("standings", y, "round", rd, "checked")
print("TOTAL MISMATCHES:", bad)

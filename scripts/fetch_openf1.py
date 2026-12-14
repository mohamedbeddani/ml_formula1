"""Download OpenF1 data (2023+): sessions, laps (sector times), weather, and car telemetry
(speed, throttle, brake, RPM, gear, DRS) for each race/sprint fastest lap.
Raw JSON responses are stored unchanged under raw/openf1/. Resumable."""
import json
import os
import time
from datetime import datetime, timedelta, timezone

import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "raw", "openf1")
os.makedirs(OUT, exist_ok=True)
BASE = "https://api.openf1.org/v1/"
S = requests.Session()
S.headers["User-Agent"] = "f1-historical-data-collector"
YEARS = range(2023, 2027)
TYPES = {"Race", "Qualifying", "Sprint", "Sprint Qualifying", "Sprint Shootout"}


def get(endpoint, params, path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    for attempt in range(8):
        try:
            r = S.get(BASE + endpoint, params=params, timeout=120)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            if r.status_code == 404:
                data = []
            else:
                r.raise_for_status()
                data = r.json()
            if isinstance(data, dict):  # error payload
                if "detail" in data or "error" in data:
                    time.sleep(10)
                    continue
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            time.sleep(0.4)
            return data
        except (requests.RequestException, ValueError) as ex:
            print("retry", endpoint, params, ex, flush=True)
            time.sleep(10)
    raise RuntimeError(f"failed {endpoint} {params}")


def main():
    now = datetime.now(timezone.utc)
    for y in YEARS:
        sessions = get("sessions", {"year": y}, os.path.join(OUT, f"sessions_{y}.json"))
        get("meetings", {"year": y}, os.path.join(OUT, f"meetings_{y}.json"))
        for s in sessions:
            if s["session_name"] not in TYPES and s["session_type"] not in TYPES:
                continue
            if s.get("is_cancelled"):
                continue
            end = datetime.fromisoformat(s["date_end"])
            if end > now - timedelta(hours=3):
                continue
            k = s["session_key"]
            d = os.path.join(OUT, str(k))
            os.makedirs(d, exist_ok=True)
            laps = get("laps", {"session_key": k}, os.path.join(d, "laps.json"))
            get("weather", {"session_key": k}, os.path.join(d, "weather.json"))
            get("drivers", {"session_key": k}, os.path.join(d, "drivers.json"))
            if s["session_name"] in ("Race", "Sprint") and laps:
                valid = [l for l in laps if l.get("lap_duration") and l.get("date_start")]
                if valid:
                    fl = min(valid, key=lambda l: l["lap_duration"])
                    t0 = datetime.fromisoformat(fl["date_start"])
                    t1 = t0 + timedelta(seconds=fl["lap_duration"])
                    car = get("car_data", {"session_key": k, "driver_number": fl["driver_number"],
                                           "date>": t0.isoformat(), "date<": t1.isoformat()},
                              os.path.join(d, "car_data_fastest_lap.json"))
                    with open(os.path.join(d, "fastest_lap.json"), "w", encoding="utf-8") as f:
                        json.dump(fl, f)
            print(y, s["session_name"], s["location"], k, "laps", len(laps), flush=True)


if __name__ == "__main__":
    main()

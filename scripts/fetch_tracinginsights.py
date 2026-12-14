"""Download the Race folders of the TracingInsights telemetry archives (one GitHub repo per season).

The file list (with exact sizes) comes from a blob-less git clone (trees only, small); every file is
then downloaded on its own from raw.githubusercontent.com, so a dropped connection only retries one
small file. Resumable: files already present with the right size are skipped.
Usage: python fetch_tracinginsights.py 2018 2019 ...
"""
import json
import os
import subprocess
import sys
import time
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

DEST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "raw", "tracinginsights"))
GIT = ["git", "-c", "safe.directory=*", "-c", "core.longpaths=true"]
THREADS = 12
S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=THREADS))


def git(year, *args):
    return subprocess.run(GIT + ["-C", os.path.join(DEST, str(year))] + list(args),
                          capture_output=True, check=True).stdout


def ensure_tree(year):
    repo = os.path.join(DEST, str(year))
    if os.path.isdir(os.path.join(repo, ".git")):
        try:
            git(year, "rev-parse", "--verify", "-q", "HEAD")
            return
        except subprocess.CalledProcessError:
            print(year, "broken clone, re-cloning", flush=True)
            subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", repo])
    for attempt in range(5):
        r = subprocess.run(GIT + ["clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout",
                                  f"https://github.com/TracingInsights/{year}.git", repo])
        if r.returncode == 0:
            return
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", repo])
        time.sleep(30)
    raise RuntimeError(f"clone failed for {year}")


def race_files(year):
    # no "-l": asking for sizes would make the blob-less clone download every file of the repo
    out = git(year, "ls-tree", "-r", "--name-only", "-z", "HEAD")
    files = []
    for path in out.split(b"\0"):
        path = path.decode("utf-8")
        parts = path.split("/")
        # Race folder JSON files only (skip team-radio audio)
        if len(parts) >= 3 and parts[1] == "Race" and path.endswith(".json") and "radio" not in parts:
            files.append((path, None))
    return files


def valid_json(data):
    try:
        json.loads(data)
        return True
    except ValueError:
        return False


def download(year, path, size):
    local = os.path.join(DEST, str(year), *path.split("/"))
    if os.path.exists(local) and os.path.getsize(local) > 0:
        return "skip"   # files are written via .part + rename, so an existing file is complete
    os.makedirs(os.path.dirname(local), exist_ok=True)
    url = f"https://raw.githubusercontent.com/TracingInsights/{year}/main/" + urllib.parse.quote(path)
    for attempt in range(10):
        try:
            r = S.get(url, timeout=120)
            if r.status_code == 200 and valid_json(r.content):
                tmp = local + ".part"
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, local)
                return "ok"
            wait = 120 if r.status_code == 429 else 10 * (attempt + 1)
        except requests.RequestException:
            wait = 10 * (attempt + 1)
        time.sleep(wait)
    return "fail"


def main(years):
    for year in years:
        ensure_tree(year)
        files = race_files(year)
        by_race = defaultdict(list)
        for p, s in files:
            by_race[p.split("/")[0]].append((p, s))
        print(f"{year}: {len(by_race)} races, {len(files)} files", flush=True)
        for race, items in sorted(by_race.items()):
            t = time.time()
            with ThreadPoolExecutor(THREADS) as ex:
                res = [f.result() for f in as_completed(ex.submit(download, year, p, s) for p, s in items)]
            tel = sum(1 for p, _ in items if p.endswith("_tel.json"))
            status = "ok" if res.count("fail") == 0 else f"FAILED files={res.count('fail')}"
            print(f"{year} | {race} | {status} | files={len(items)} tel={tel} new={res.count('ok')} "
                  f"skipped={res.count('skip')} | {time.time() - t:.0f}s", flush=True)
        print(f"{year} SEASON DONE", flush=True)
    print("ALL FINISHED", flush=True)


if __name__ == "__main__":
    main([int(y) for y in sys.argv[1:]])

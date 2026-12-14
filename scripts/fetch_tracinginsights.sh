#!/usr/bin/env bash
# Download only the Race folders of the TracingInsights telemetry archives (one repo per season),
# one race at a time so a dropped connection only retries that race. Resumable.
# Usage: bash fetch_tracinginsights.sh 2018 2020 ...
set -u
export MSYS_NO_PATHCONV=1   # stop Git Bash rewriting "/Race/" patterns into Windows paths
DEST=/d/data_formula1/raw/tracinginsights
G="git -c safe.directory=* -c core.longpaths=true"
mkdir -p "$DEST"
for y in "$@"; do
  cd "$DEST" || exit 1
  if [ -d "$y/.git" ] && ! $G -C "$y" rev-parse --verify -q HEAD >/dev/null; then
    echo "$y partial clone found, re-cloning"; rm -rf "$y"
  fi
  [ -d "$y/.git" ] && find "$y/.git" -name "*.lock" -delete   # stale locks from interrupted runs
  if [ ! -d "$y/.git" ]; then
    $G clone -q --depth 1 --filter=blob:none --no-checkout "https://github.com/TracingInsights/$y.git" "$y" || { echo "$y CLONE FAILED"; continue; }
  fi
  cd "$y" || continue
  # race folders = top-level dirs that contain a Race subfolder in the commit
  mapfile -t races < <($G ls-tree -d --name-only HEAD | while read -r d; do
      $G ls-tree -d --name-only "HEAD:$d" 2>/dev/null | grep -qx "Race" && echo "$d"; done)
  patterns=()
  for r in "${races[@]}"; do
    patterns+=("/$r/Race/")
    ok=0
    for attempt in 1 2 3 4 5 6; do
      $G sparse-checkout set --no-cone "${patterns[@]}" 2>>"$DEST/_errors.log" && \
      $G checkout -q -f main 2>>"$DEST/_errors.log" && \
      [ -z "$($G status --porcelain --untracked-files=no 2>/dev/null | head -1)" ] && { ok=1; break; }
      sleep 20
    done
    n=$(find "$r/Race" -name "*_tel.json" 2>/dev/null | wc -l)
    [ $ok = 1 ] && echo "$y | $r | ok | tel_files=$n" || echo "$y | $r | FAILED after retries | tel_files=$n"
  done
  echo "$y SEASON DONE races=${#races[@]} tel_files=$(find . -name '*_tel.json' -not -path './.git/*' | wc -l) size=$(du -sh --exclude=.git . | cut -f1)"
done
echo "ALL FINISHED"

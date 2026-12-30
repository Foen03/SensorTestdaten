#!/bin/bash
# New reconstruction: bash scripts/run_all.sh /absolute/path/to/rosbag.mcap
# Rebuild from stage 4d: bash scripts/run_all.sh --mesh /absolute/path/to/run
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-"$ROOT/.venv/bin/python"}
usage() {
    echo "Usage: bash scripts/run_all.sh [--check] FILE.mcap | --mesh RUN_DIR"
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ ! -x "$PY" ]]; then echo "Python fehlt: $PY (siehe README.md)" >&2; exit 1; fi
if [[ ! ${WORKERS:-1} =~ ^[1-9][0-9]*$ ]]; then echo "WORKERS muss positiv und ganzzahlig sein" >&2; exit 2; fi
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
export MPLCONFIGDIR="$ROOT/.cache"
export PYTHONUNBUFFERED=1
step() { echo "=== $1"; "$PY" "$ROOT/scripts/$1" "${@:2}"; }
if [[ ${1:-} == --mesh ]]; then
    [[ $# == 2 ]] || { usage >&2; exit 2; }
    PIPELINE_OUT="$(cd "$2" && pwd)"
    export PIPELINE_OUT
    for file in 4_geometry/objects.npz reports/input.json; do
        [[ -f "$PIPELINE_OUT/$file" ]] || { echo "Fehlt: $PIPELINE_OUT/$file" >&2; exit 1; }
    done
    MCAP="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["file"])' "$PIPELINE_OUT/reports/input.json")"
else
    check=false
    if [[ ${1:-} == --check ]]; then check=true; shift; fi
    [[ $# == 1 ]] || { usage >&2; exit 2; }
    src=$1
    [[ -f "$src" ]] || { echo "Datei fehlt: $src" >&2; exit 1; }
    MCAP="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
    export MCAP
    mkdir -p "$ROOT/runs"
    PIPELINE_OUT="$(mktemp -d "$ROOT/runs/$(basename "$src" .mcap).XXXXXX")"
    export PIPELINE_OUT
    echo "Output: $PIPELINE_OUT"
    step preflight.py
    if $check; then exit 0; fi
    step 1_extract.py lidar
    WORKERS=${WORKERS:-5} step 1_extract.py images
    for name in 2_slam 2b_camera_calib 3a_segment 3b_clean 4a_ground 4b_buildings 4c_objects; do
        step "$name.py" 2>&1 | tee "$PIPELINE_OUT/reports/$name.txt"
    done
fi
export MCAP
cd "$PIPELINE_OUT"
step 4d_visibility.py 2>&1 | tee reports/visibility.txt
step 4e_cars.py 2>&1 | tee reports/cars.txt
step 5_usd.py 2>&1 | tee reports/build.txt
step 5b_details.py 2>&1 | tee reports/details.txt
step 5c_drive.py 2>&1 | tee reports/corridor.txt
step validate.py 2>&1 | tee reports/validation.txt
step 6_check.py 2>&1 | tee reports/quality.txt
step 7_preview.py 2>&1 | tee reports/render.txt
step package.py 2>&1 | tee reports/package.txt
echo "USD folder: $PIPELINE_OUT/5_usd"

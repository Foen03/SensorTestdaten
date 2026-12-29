#!/bin/bash
# New reconstruction: bash scripts/run_all.sh /absolute/path/to/rosbag.mcap
# Rebuild from stage 4c: bash scripts/run_all.sh --mesh /absolute/path/to/run
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-"$ROOT/.venv/bin/python"}
export MPLCONFIGDIR="$ROOT/.cache"
export PYTHONUNBUFFERED=1
step() { echo "=== $1"; "$PY" "$ROOT/scripts/$1" "${@:2}"; }
if [[ ${1:-} == --mesh ]]; then
    export ASTRA_OUT="$(cd "${2:?run folder required}" && pwd)"
    test -f "$ASTRA_OUT/4_geometry/objects.npz"
    export MCAP="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["file"])' "$ASTRA_OUT/reports/input.json")"
else
    src=${1:?pass an MCAP path}
    export MCAP="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
    test -f "$MCAP"
    mkdir -p "$ROOT/runs"
    export ASTRA_OUT="$(mktemp -d "$ROOT/runs/$(basename "$src" .mcap).XXXXXX")"
    echo "Output: $ASTRA_OUT"
    step preflight.py
    step 1_extract.py lidar
    WORKERS=5 step 1_extract.py images
    for name in 2_slam 2b_camera_calib 3a_segment 3b_clean 4a_ground 4b_buildings 4c_objects; do
        step "$name.py" 2>&1 | tee "$ASTRA_OUT/reports/$name.txt"
    done
fi
cd "$ASTRA_OUT"
step 4d_visibility.py 2>&1 | tee reports/visibility.txt
step 5_usd.py 2>&1 | tee reports/build.txt
step 5b_details.py 2>&1 | tee reports/details.txt
step 5c_drive.py 2>&1 | tee reports/corridor.txt
step validate.py 2>&1 | tee reports/validation.txt
step 6_check.py 2>&1 | tee reports/astra.txt
step 7_preview.py 2>&1 | tee reports/render.txt
step package.py 2>&1 | tee reports/package.txt
echo "USD folder: $ASTRA_OUT/5_usd"

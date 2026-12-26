#!/bin/bash
# Ganze Kette MCAP -> USD.
#   PY=/pfad/zu/python bash scripts/run_all.sh
# Andere Aufnahme:  MCAP=/pfad/aufnahme.mcap PY=... bash scripts/run_all.sh
# Schritt 3a (Bildsegmentierung) dauert mit Abstand am laengsten und ueberspringt schon vorhandene Bilder.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
step() { echo "=== $*"; "$PY" "$@"; }

step 1_extract.py lidar
WORKERS=5 step 1_extract.py images &         # laeuft neben dem SLAM, der nur LiDAR und INS braucht
IMAGES=$!
step 2_slam.py
wait $IMAGES
step 2b_camera_calib.py
step 3a_segment.py
step 3b_clean.py
step 4a_ground.py
step 4b_buildings.py                         # braucht das Bodenmodell aus 4a
step 4c_objects.py
step 5_usd.py
step 6_check.py
step 7_preview.py

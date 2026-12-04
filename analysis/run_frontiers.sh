#!/usr/bin/env bash
# The revision analyses (frontiers_*.py), after run_all.sh: B2 and B3 read its step 05 and 12 outputs in HURR_OUT.
# Usage (from this folder):  HURR_DATA=/path/to/upstream/tables bash run_frontiers.sh
#   HURR_DATA     pipeline output folder, with tiers/ and frontiers/ (see ../README.md)
#   HURR_OUT      the run_all.sh output folder (default: ./out); panel runs are cached in HURR_OUT/frontiers
#   FRONTIERS     output folder (default: ../revision_frontiers)
#   SP_REGISTRY   optional S&P vessel export; B7 then adds the S&P ship type of class "other"
set -euo pipefail
cd "$(dirname "$0")"
: "${HURR_DATA:?set HURR_DATA to the pipeline output folder}"
export HURR_OUT="${HURR_OUT:-$PWD/out}"
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
mkdir -p "$HURR_OUT/logs"
for s in A1 A2 A3 A4 A5 A6 B1 B2 B3 B4 B5_B6 B7 B8; do
  echo "=== frontiers_$s  $(date '+%H:%M:%S')"
  python3 "frontiers_$s.py" > "$HURR_OUT/logs/frontiers_$s.log" 2>&1 \
    || { echo "failed: see $HURR_OUT/logs/frontiers_$s.log"; exit 1; }
done
echo "revision analyses done: ${FRONTIERS:-$(realpath ../revision_frontiers)}"

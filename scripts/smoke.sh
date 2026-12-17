#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

example=Uni-Mol/unimol_docking_v2/example_data
out=screening_results/smoke
mkdir -p "$out"
printf 'Identifier,sdf_path\nexample,%s/ligand.sdf\n' "$example" > "$out/example.csv"
python inference_data_prep.py \
    --protein "$example/protein.pdb" --label-ligand "$example/ligand.sdf" \
    --grid "$example/docking_grid.json" --ligands "$out/example.csv" \
    --prepared-data "$out/example.pkl" --conf-size 1 --num-workers 1
PREPARED_DATA="$out/example.pkl" OUTPUT="$out" BATCH_SIZE=1 DEVICE=cpu bash scripts/screen.sh
python - "$out/screening_results.csv" <<'PY'
import csv
import math
import sys

with open(sys.argv[1], newline="") as results:
    rows = list(csv.DictReader(results))
if (len(rows) != 1 or rows[0]["identifier"] != "example"
        or not all(math.isfinite(float(rows[0][key])) for key in ("score_max", "score_mean"))):
    raise SystemExit("Unexpected screening output")
print("Smoke test passed: one example with finite scores.")
PY

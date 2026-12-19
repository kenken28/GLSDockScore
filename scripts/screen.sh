#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

checkpoint="${CHECKPOINT:-./checkpoints/docking_score_regression/checkpoint_final.pt}"
if [[ ${1:-} == --finetuned ]]; then
    checkpoint="./checkpoints/docking_score_regression_new/checkpoint_best.pt"
    shift
fi
if (( $# )); then
    echo "Usage: bash scripts/screen.sh [--finetuned]" >&2
    exit 2
fi
ligands="${LIGANDS:-./dataset/PubChemLite_CCSbase_20250905.csv}"
prepared="${PREPARED_DATA:-./dataset/screening_ligands/PubChemLite_processed.pkl}"
protein="./dataset/6LOX/6LOX.pdb"
reference="./dataset/6LOX/6LOX_lig.sdf"

for file in ./dataset/dict_mol.txt ./dataset/dict_pkt.txt; do
    [[ -s "$file" ]] || { echo "Missing $file. See README.md for required files." >&2; exit 1; }
done
if [[ ! -s "$checkpoint" ]] || head -c 64 "$checkpoint" | grep -q 'git-lfs.github.com/spec'; then
    echo "Missing trained model at $checkpoint. See README.md section 3 for the download or section 5 for local training." >&2
    exit 1
fi

# Reusing a previous sample is an explicit choice, never inferred from stray files.
if [[ -z "${PREPARED_DATA:-}" ]]; then
    for file in "$protein" "$reference" "$ligands"; do
        [[ -s "$file" ]] || { echo "Missing $file. See README.md for screening inputs." >&2; exit 1; }
    done
    python inference_data_prep.py \
        --protein "$protein" --label-ligand "$reference" --grid ./dataset/6LOX/6LOX_lig.json \
        --ligands "$ligands" --prepared-data "$prepared" \
        --conf-size "${CONF_SIZE:-5}" --num-workers "${NUM_WORKERS:-4}" \
        --max-ligands "${MAX_LIGANDS:-100}"
fi

python inference_screening.py \
    --checkpoint "$checkpoint" --prepared-data "$prepared" \
    --output "${OUTPUT:-./screening_results}" \
    --batch-size "${BATCH_SIZE:-2}" --device "${DEVICE:-auto}"

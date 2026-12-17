#!/bin/bash

pubchemlite_data_path="./dataset/PubChemLite_CCSbase_20250905.csv"
prepared_data_dir="./dataset/screening_ligands"
prepared_data_path="${prepared_data_dir}/PubChemLite_processed.pkl"
screen_results_dir="./screening_results"
model_checkpoint_path="./checkpoints/docking_score_regression/checkpoint_final.pt"


# Prepare ligand data for screening if prepared data does not exist
if [[ ! -d ${prepared_data_dir} ]] || [[ "$(find ${prepared_data_dir} -maxdepth 1 -type f -name "*.pkl" | wc -l)" -eq 0 ]]; then
    python ./inference_data_prep.py \
      --protein "./dataset/6LOX/6LOX.pdb" \
      --label-ligand "./dataset/6LOX/6LOX_lig.sdf" \
      --grid "./dataset/6LOX/6LOX_lig.json" \
      --ligands $pubchemlite_data_path \
      --prepared-data $prepared_data_path \
      --conf-size 5 \
      --chunk-size 10000 \
      --num-workers 16 \
      --max-ligands 100  # parameter for testing, remove to process all ligands
fi

# Screen prepared ligands if prepared data exists
if [ "$(find ${prepared_data_dir} -maxdepth 1 -type f -name "*.pkl" | wc -l)" -gt 0 ]; then
    python ./inference_screening.py \
      --checkpoint $model_checkpoint_path \
      --prepared-data $prepared_data_dir \
      --output $screen_results_dir \
      --batch-size 64 \
      --device "cuda"
else
    echo "[Error] Prepared screening data file does not exist."
fi
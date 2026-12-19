#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

data=./dataset
weights=./weights/unimol_docking_v2_240517.pt
run=docking_score_regression_new
options=()
if [[ ! -s "$weights" ]]; then
    echo "Missing $weights. Run bash scripts/download_weights.sh first." >&2
    exit 1
fi
for file in "$data/dict_mol.txt" "$data/dict_pkt.txt"; do
    [[ -s "$file" ]] || { echo "Missing $file. See README.md for training inputs." >&2; exit 1; }
done

if [[ ${1:-} == --smoke ]]; then
    shift
    python prepare_training_data.py --smoke
    data=./dataset/smoke
    run=smoke
    options=(--batch-size 1 --max-epoch 1 --max-update 1 --save-validate-score)
elif [[ ! -s "$data/train.lmdb" || ! -s "$data/valid.lmdb" ]]; then
    python prepare_training_data.py
fi
for split in train valid; do
    [[ -s "$data/$split.lmdb" ]] || { echo "Missing $data/$split.lmdb" >&2; exit 1; }
done

python train_docking_score.py \
    --data "$data" --finetune-docking-model "$weights" \
    --train-subset train --valid-subset valid --freeze-pretrained-layers \
    --task docking_pose_v2_with_score --loss docking_pose_v2_with_score --arch docking_pose_v2_with_score \
    --batch-size 32 --max-epoch 50 --warmup-updates 1000 --total-num-update 100000 --seed 42 \
    --lr 1e-4 --weight-decay 0.00001 --clip-norm 1.0 --optimizer adam --lr-scheduler cosine \
    --score-loss-weight 1.0 --score-loss-type mse --score-head-hidden-dim 64 \
    --checkpoint-dir ./checkpoints --save-interval 5 --validate-interval 1 --patience 10 --log-interval 100 \
    --wandb-project GLS1_docking_with_score --wandb-run-name "$run" \
    --no-wandb "${options[@]}" "$@"

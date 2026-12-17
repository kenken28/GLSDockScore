#!/bin/bash

train_data_path="./dataset/train.lmdb"
valid_data_path="./dataset/valid.lmdb"

# Prepare training and validation data if they don't exist
if [[ ! -f "$train_data_path" ]] || [[ ! -f "$valid_data_path" ]]; then
    python ./prepare_training_data.py
fi

# Train model
if [ -f "$train_data_path" ] || [ -f "$valid_data_path" ]; then
    python ./train_docking_score.py \
        --data "./dataset" \
        --finetune-docking-model "./weights/unimol_docking_v2_240517.pt" \
        --train-subset train --valid-subset valid --freeze-pretrained-layers \
        --task docking_pose_v2_with_score --loss docking_pose_v2_with_score --arch docking_pose_v2_with_score \
        --batch-size 32 --max-epoch 50 --warmup-updates 1000 --total-num-update 100000 --seed 42 \
        --lr 1e-4 --weight-decay 0.00001 --clip-norm 1.0 --optimizer adam --lr-scheduler cosine \
        --score-loss-weight 1.0 --score-loss-type "mse" --score-head-hidden-dim 64 \
        --checkpoint-dir "./checkpoints" --save-interval 5 --validate-interval 1 --patience 10 --log-interval 100 \
        --wandb-project "GLS1_docking_with_score" --wandb-run-name "docking_score_regression_new" \
        --no-wandb # remove this parameter to enable wandb logging
fi
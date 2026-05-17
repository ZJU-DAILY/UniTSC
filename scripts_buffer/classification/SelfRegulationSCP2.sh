#!/usr/bin/env bash
set -euo pipefail

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/classification" ]; then
    mkdir ./logs/classification
fi
model_name=classification

root_path_name=./datasets/SelfRegulationSCP2
data_path_name=SelfRegulationSCP2.ts
data_name=SelfRegulationSCP2
data_type=UEA

python -u buffer_cls.py \
  --task_name 'classification' \
  --is_training 1 \
  --root_path $root_path_name \
  --data_path $data_path_name \
  --model_id $data_name \
  --model $model_name \
  --data $data_type \
  --data_name $data_name \
  --e_layers 3 \
  --n_heads 4 \
  --d_model 32 \
  --d_ff 64 \
  --patch_len 64 \
  --stride 32 \
  --des 'Exp' \
  --train_epochs 30 \
  --itr 1 --batch_size 32 --lr_teacher 0.001 >./logs/classification/'buffer_'$model_name'_'$data_name.log
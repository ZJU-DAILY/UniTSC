#!/usr/bin/env bash
set -euo pipefail

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/Imputation" ]; then
    mkdir ./logs/Imputation
fi
seq_len=96
model_name=ours

root_path_name=./datasets/ETT-small
data_path_name=ETTh2.csv
data_name=ETTh2
data_type=ETTh2


# for pred_len in 96 192 336
for mask_rate in 0.125 0.25 0.375 0.5
do
    python -u distill_imputation.py \
      --task_name 'imputation' \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $data_name'_'$seq_len \
      --model $model_name \
      --data $data_type \
      --data_name $data_name \
      --features M \
      --seq_len $seq_len \
      --enc_in 7 \
      --e_layers 3 \
      --n_heads 4 \
      --d_model 16 \
      --d_ff 64 \
      --des 'Exp' \
      --train_epochs 50 \
      --mask_rate $mask_rate \
      --itr 1 --batch_size 64 >./logs/Imputation/'distill_'$model_name'_'$data_name'_'$mask_rate.log
done
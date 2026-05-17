#!/usr/bin/env bash
set -euo pipefail

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
seq_len=96
model_name=ours

root_path_name=./datasets/ETT-small
data_path_name=ETTh1.csv
data_name=ETTh1
data_type=ETTh1


# for pred_len in 96 192 336
for pred_len in 192 336
do
    python -u buffer_forecast.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $data_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_type \
      --data_name $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --e_layers 3 \
      --n_heads 4 \
      --d_model 16 \
      --d_ff 64 \
      --patch_len 16 \
      --stride 8 \
      --des 'Exp' \
      --train_epochs 50 \
      --itr 1 --batch_size 64 --lr_teacher 0.001 >./logs/LongForecasting/'buffer'$model_name'_'$data_name'_'$seq_len'_'$pred_len.log
done
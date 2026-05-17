#!/usr/bin/env bash
set -euo pipefail

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/anomaly_detection" ]; then
    mkdir ./logs/anomaly_detection
fi
seq_len=100
model_name=ours

root_path_name=./datasets/SMAP
data_path_name=SMAP.csv
data_name=SMAP
data_type=SMAP


python -u buffer_ad.py \
--is_training 1 \
--task_name 'anomaly_detection' \
--root_path $root_path_name \
--data_path $data_path_name \
--model_id $data_name \
--model $model_name \
--data $data_type \
--data_name $data_name \
--features M \
--seq_len $seq_len \
--enc_in 25 \
--c_out 25 \
--e_layers 3 \
--n_heads 4 \
--d_model 64 \
--d_ff 128 \
--anomaly_ratio 1 \
--des 'Exp' \
--train_epochs 10 \
--itr 1 --batch_size 128 --lr_teacher 0.0001>./logs/anomaly_detection/'buffer_'$model_name'_'$data_name.log

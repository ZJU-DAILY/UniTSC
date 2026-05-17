#!/usr/bin/env bash
set -euo pipefail


seq_len=100
model_name=ours

root_path_name=./datasets/SMD
data_path_name=SMD.csv
data_name=SMD
data_type=SMD


python -u distill_ad.py \
--is_training 1 \
--root_path $root_path_name \
--data_path $data_path_name \
--model_id $data_name \
--model $model_name \
--data $data_type \
--data_name $data_name \
--features M \
--seq_len $seq_len \
--enc_in 38 \
--c_out 38 \
--e_layers 3 \
--n_heads 4 \
--d_model 64 \
--d_ff 128 \
--anomaly_ratio 0.5 \
--des 'Exp' \
--train_epochs 10 \
--batch_syn 128 \
--syn_steps 8 \
--max_start_epoch 5 \
--itr 1 --batch_size 128 >./logs/anomaly_detection/'distill_'$model_name'_'$data_name.log

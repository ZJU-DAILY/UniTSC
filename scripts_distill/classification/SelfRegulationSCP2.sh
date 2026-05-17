
model_name=classification

root_path_name=./datasets/SelfRegulationSCP2
data_path_name=SelfRegulationSCP2.ts
data_name=SelfRegulationSCP2
data_type=UEA

for spc in 1 5 10
do
  python -u distill_cls.py \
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
    --train_epochs 50 \
    --spc $spc \
    --batch_syn 5 \
    --syn_steps 10 \
    --itr 1 --batch_size 64 >./logs/classification/'distill_'$model_name'_'$data_name'_'$spc.log
done
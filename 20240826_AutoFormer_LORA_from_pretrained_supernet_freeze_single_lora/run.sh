for lora_rank in 1 2 4 8 16
do

python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--output ./results/train/Autoformer_t_tas_lora_supernet_freeze_rank_${lora_rank}_supernet_400ep_trained --batch-size 128 --num_workers 5 --lora_ranks ${lora_rank} --router_temp_max 1.0 --router_temp_min 1.0 --supernet_train_path ../autoformer_t_400ep.pth
    
done    

# for router_lr in 5e-5 1e-5 5e-6 1e-6 1e-4
# do
# python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
# --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
# --output ./results/train/Autoformer_t_tas_lora_supernet_freeze_router_lr_${router_lr}_rank_1_16_temp_10_1 --batch-size 128 --num_workers 5 --lora_ranks 1 2 4 8 16 --router_temp_max 10.0 --router_temp_min 1.0 --router_lr $router_lr

# done

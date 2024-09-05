<<<<<<< HEAD
python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--output ./results/train/Autoformer_t_tas_lora_supernet_freeze_fourier_embed_1_16_ent_reg_1.0_cos_decay_head_proj_lora_router_var3 --batch-size 128 --num_workers 5 --lora_ranks 1 2 4 8 16 --entropy_weight_max 1
||||||| merged common ancestors
=======
python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--output ./results/train/Autoformer_t_tas_lora_supernet_freeze_fourier_embed_1_16_ent_reg_1.0_cos_decay_head_proj_lora_router_var2 --batch-size 128 --num_workers 5 --lora_ranks 1 2 4 8 16 --entropy_weight_max 1
>>>>>>> rev

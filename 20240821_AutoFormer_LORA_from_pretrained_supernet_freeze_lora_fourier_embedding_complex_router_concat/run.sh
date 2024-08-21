python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--batch-size 128 --num_workers 5 --lora_ranks 1 2 4 8 16 --num_layers 5 --hidden_dim 256 \
--output ./results/train/Autoformer_t_tas_lora_supernet_freeze_fourier_embed_1_16_router_concat_num_layers_5_hidden_dim_256 

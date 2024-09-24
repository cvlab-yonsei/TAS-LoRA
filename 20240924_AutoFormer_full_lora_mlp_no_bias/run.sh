python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--output ./results/train/Autoformer_t_tas_full_lora_1_16_mlp_no_bias --batch-size 128 --num_workers 5 --lora_ranks 1 2 4 8 16 \
--supernet_pretrained_path ../autoformer_t_500ep.pth 
    

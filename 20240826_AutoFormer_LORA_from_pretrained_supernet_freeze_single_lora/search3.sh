CUDA_VISIBLE_DEVICES=3, python -m torch.distributed.launch --nproc_per_node=1 --use_env evolution.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --resume ./results/train/Autoformer_t_tas_lora_supernet_freeze_rank_16/checkpoint.pth \
--min-param-limits 4 --param-limits 6 --data-set EVO_IMNET --output_dir './results/search/Autoformer_t_tas_lora_supernet_freeze_rank_16_small' --batch-size 256 \
--dist_url tcp://127.0.0.1:23451 --lora_ranks 16

CUDA_VISIBLE_DEVICES=3, python -m torch.distributed.launch --nproc_per_node=1 --use_env evolution.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --resume ./results/train/Autoformer_t_tas_lora_supernet_freeze_rank_16/checkpoint.pth \
--min-param-limits 6 --param-limits 7.5 --data-set EVO_IMNET --output_dir './results/search/Autoformer_t_tas_lora_supernet_freeze_rank_16_mid' --batch-size 256 \
--dist_url tcp://127.0.0.1:23451 --lora_ranks 16

CUDA_VISIBLE_DEVICES=3, python -m torch.distributed.launch --nproc_per_node=1 --use_env evolution.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --resume ./results/train/Autoformer_t_tas_lora_supernet_freeze_rank_16/checkpoint.pth \
--min-param-limits 7.5 --param-limits 9 --data-set EVO_IMNET --output_dir './results/search/Autoformer_t_tas_lora_supernet_freeze_rank_16_large' --batch-size 256 \
--dist_url tcp://127.0.0.1:23451 --lora_ranks 16
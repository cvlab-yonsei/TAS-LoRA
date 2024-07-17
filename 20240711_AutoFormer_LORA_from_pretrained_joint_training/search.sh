CUDA_VISIBLE_DEVICES=0, python -m torch.distributed.launch --nproc_per_node=1 --use_env evolution.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --resume ./weights/Autoformer_t_tas_lora_supernet_lr_1e-5.pth \
--min-param-limits 4 --param-limits 6 --data-set EVO_IMNET --output_dir './results/search/Autoformer_t_tas_lora_supernet_lr_1e-5' --batch-size 256

CUDA_VISIBLE_DEVICES=0, python -m torch.distributed.launch --nproc_per_node=1 --use_env evolution.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --resume ./weights/Autoformer_t_tas_lora_supernet_lr_5e-5.pth \
--min-param-limits 4 --param-limits 6 --data-set EVO_IMNET --output_dir './results/search/Autoformer_t_tas_lora_supernet_lr_5e-5' --batch-size 256
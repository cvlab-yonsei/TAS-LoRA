python -m torch.distributed.launch --nproc_per_node=4 --use_env evolution.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --dist-eval --cfg ./experiments/supernet/supernet-S.yaml --resume ../autoformer_S_500ep.pth \
--min-param-limits 0 --param-limits 23 --data-set EVO_IMNET --output_dir search/autoformer_s_500ep_baseline/min_0_max_30
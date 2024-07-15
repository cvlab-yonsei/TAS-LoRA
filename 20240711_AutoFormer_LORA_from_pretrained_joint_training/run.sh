CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--output ./results/train/Autoformer_t_tas_lora_supernet_lr_5e-5 --batch-size 128 --num_workers 10 --supernet_finetune_lr 5e-5 --dist_url tcp://127.0.0.1:23456

CUDA_VISIBLE_DEVICES=4,5,6,7 python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--output ./results/train/Autoformer_t_tas_lora_supernet_lr_5e-5 --batch-size 128 --num_workers 10 --supernet_finetune_lr 5e-5 --dist_url tcp://127.0.0.1:23456

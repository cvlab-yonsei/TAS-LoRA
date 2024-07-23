CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--output ./results/train/Autoformer_t_tas_lora_supernet_lr_1e-6 --batch-size 128 --num_workers 10 --supernet_finetune_lr 1e-6

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 100 --warmup-epochs 0 \
--output ./results/train/Autoformer_t_tas_lora_supernet_lr_5e-7 --batch-size 128 --num_workers 10 --supernet_finetune_lr 5e-7

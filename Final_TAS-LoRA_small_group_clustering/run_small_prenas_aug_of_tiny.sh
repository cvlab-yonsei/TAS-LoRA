for target_num_groups in 27 18 12 8
do

for max_bias in 3.86
do

for lora_rank in 8
do

for lora_warmup_lr in 1e-5 
do


for num_experts in 27
do
    for lora_lr in 5e-4
    do
        for router_lr in 1e-1
        do 
            for router_warmup_epochs in 5
            do
                for router_warmup_lr in 0
                do
                    CUDA_VISIBLE_DEVICES=4,5,6,7 python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train_small_prenas_aug_of_tiny.py --data-path /dataset/ILSVRC2012 --gp \
                    --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-S.yaml --epochs 50 --warmup-epochs 0 \
                    --output ./results/train_reproduced_prenas_aug_of_TINY/target_num_groups_$target_num_groups \
                    --batch-size 256 --num_workers 5 --lora_rank $lora_rank\
                    --supernet_pretrained_path /home/data_jm/Cream/AutoFormer/Autoformer_S_prenas_ep500/checkpoint.pth \
                    --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
                    --lora_lr $lora_lr --num_experts $target_num_groups --lora_warmup_lr $lora_warmup_lr --max_bias $max_bias  --target_num_groups $target_num_groups
                done
            done
        done
    done
done
done
done
done
done

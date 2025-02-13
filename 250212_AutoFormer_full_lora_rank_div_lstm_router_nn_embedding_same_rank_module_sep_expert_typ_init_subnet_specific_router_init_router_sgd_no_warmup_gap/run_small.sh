for lora_rank in 16
do

for num_experts in 27
do
    for lora_lr in 5e-4
    do
        for router_lr in 1e-1
        do 
            for router_warmup_epochs in 0
            do
                for router_warmup_lr in 0
                do

                    CUDA_VISIBLE_DEVICES=4,5,6,7  python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train_small.py --data-path /dataset/ILSVRC2012 --gp \
                    --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-S.yaml --epochs 50 --warmup-epochs 0 \
                    --output ./results/train_{SMALL}/full_lora_rank_{$lora_rank}_num_experts_{$num_experts}_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_lora_lr_${lora_lr}_450ep_pretrained_50ep_train \
                    --batch-size 256 --num_workers 5 --lora_rank $lora_rank\
                    --supernet_pretrained_path /home/data_jm/Cream/AutoFormer/autoformer_S_450ep/checkpoint.pth \
                    --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
                    --lora_lr $lora_lr --num_experts $num_experts
                done
            done
        done
    done
done
done


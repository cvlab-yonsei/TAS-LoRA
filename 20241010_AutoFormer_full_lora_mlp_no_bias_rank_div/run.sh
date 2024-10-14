for router_lr in 5e-5
do 
    for router_warmup_epochs in 0
    do
        for router_warmup_lr in 0
        do

            python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
            --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
            --output ./results/train/Autoformer_t_tas_full_lora_1_16_mlp_no_bias_rank_div_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_450ep_pretrained_50ep_train_lora_ranks_full_1 \
            --batch-size 128 --num_workers 5 --lora_ranks 1 1 1 1 1 \
            --supernet_pretrained_path ../autoformer_t_450ep.pth \
            --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \

        done
    done
done

for router_lr in 5e-5
do 
    for router_warmup_epochs in 0
    do
        for router_warmup_lr in 0
        do

            python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
            --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
            --output ./results/train/Autoformer_t_tas_full_lora_1_16_mlp_no_bias_rank_div_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_450ep_pretrained_50ep_train_lora_ranks_full_2 \
            --batch-size 128 --num_workers 5 --lora_ranks 2 2 2 2 2 \
            --supernet_pretrained_path ../autoformer_t_450ep.pth \
            --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \

        done
    done
done

for router_lr in 5e-5
do 
    for router_warmup_epochs in 0
    do
        for router_warmup_lr in 0
        do

            python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
            --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
            --output ./results/train/Autoformer_t_tas_full_lora_1_16_mlp_no_bias_rank_div_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_450ep_pretrained_50ep_train_lora_ranks_full_4 \
            --batch-size 128 --num_workers 5 --lora_ranks 4 4 4 4 4 \
            --supernet_pretrained_path ../autoformer_t_450ep.pth \
            --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \

        done
    done
done

for router_lr in 5e-5
do 
    for router_warmup_epochs in 0
    do
        for router_warmup_lr in 0
        do

            python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
            --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
            --output ./results/train/Autoformer_t_tas_full_lora_1_16_mlp_no_bias_rank_div_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_450ep_pretrained_50ep_train_lora_ranks_full_8 \
            --batch-size 128 --num_workers 5 --lora_ranks 8 8 8 8 8 \
            --supernet_pretrained_path ../autoformer_t_450ep.pth \
            --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \

        done
    done
done

for router_lr in 5e-5
do 
    for router_warmup_epochs in 0
    do
        for router_warmup_lr in 0
        do

            python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
            --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
            --output ./results/train/Autoformer_t_tas_full_lora_1_16_mlp_no_bias_rank_div_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_450ep_pretrained_50ep_train_lora_ranks_full_16 \
            --batch-size 128 --num_workers 5 --lora_ranks 16 16 16 16 16 \
            --supernet_pretrained_path ../autoformer_t_450ep.pth \
            --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \

        done
    done
done
    

for rank in 8
do

for num_experts in 1
do
    for lora_lr in 5e-5 2e-5
    do
        for router_lr in 0
        do 
            for warmup_epochs in 5 10
            do
                
                    python -m torch.distributed.launch --nproc_per_node=4 --use_env single_subnet_finetune.py --data-path /dataset/ILSVRC2012 --gp \
                    --change_qk --relative_position --mode retrain --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
                    --output ./results/finetune/full_lora_rank_${rank}_num_experts_{$num_experts}_div_lstm_router_nn_embedding_no_bias_router_lr_${router_lr}_warmup_epochs_${warmup_epochs}_lora_lr_${lora_lr}_450ep_pretrained_50ep_train \
                    --batch-size 128 --num_workers 5 --lora_rank $rank\
                    --supernet_pretrained_path ../autoformer_t_450ep.pth \
                    --router_lr $router_lr \
                    --lora_lr $lora_lr --num_experts $num_experts --warmup-epochs $warmup_epochs

                done
            done
        done
    done
    
done
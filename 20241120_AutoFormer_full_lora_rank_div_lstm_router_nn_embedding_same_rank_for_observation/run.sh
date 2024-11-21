
for num_experts in 15
do
    for lora_lr in 5e-4
    do
        for router_lr in 1e-3
        do 
            for router_warmup_epochs in 0
            do
                for router_warmup_lr in 0
                do

                    python -m torch.distributed.launch --nproc_per_node=1 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
                    --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
                    --output ./results/aux \
                    --batch-size 32 --num_workers 5 --lora_rank 8\
                    --supernet_pretrained_path /home/data_jm/TAS-LORA/20241120_AutoFormer_full_lora_rank_div_lstm_router_nn_embedding_same_rank_for_observation/results/train/full_lora_rank_{8_8}_num_experts_{15}_div_lstm_router_nn_embedding_no_bias_router_lr_1e-3_warmup_epochs_0_warmup_lr_0_lora_lr_5e-4_450ep_pretrained_50ep_train/checkpoint.pth \
                    --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
                    --lora_lr $lora_lr --num_experts $num_experts

                done
            done
        done
    done
done

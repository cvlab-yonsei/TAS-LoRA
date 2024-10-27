for lora_interval_ratio in 0.7 0.3 0.9 0.1
do

    for iterative_interval in 1000
    do
        for lora_lr in 5e-4
        do
            for router_lr in 5e-4
            do 
                for router_warmup_epochs in 0
                do
                    for router_warmup_lr in 0
                    do

                        python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
                        --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
                        --output ./results/train/Autoformer_t_tas_full_lora_1_16_lstm_router_nn_embedding_bidirectional_no_bias_iterative_interval_${iterative_interval}_lora_interval_ratio_${lora_interval_ratio}router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_lora_lr_${lora_lr}_450ep_pretrained_50ep_train \
                        --batch-size 128 --num_workers 5 --lora_ranks 1 2 4 8 16 \
                        --supernet_pretrained_path ../autoformer_t_450ep.pth \
                        --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
                        --lora_lr $lora_lr --iterative_interval $iterative_interval --lora_interval_ratio $lora_interval_ratio

                    done
                done
            done
        done
    done
done


    

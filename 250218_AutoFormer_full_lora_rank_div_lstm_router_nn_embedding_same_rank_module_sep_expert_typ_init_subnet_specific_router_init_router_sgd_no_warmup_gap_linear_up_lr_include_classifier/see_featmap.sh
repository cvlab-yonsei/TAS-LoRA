for max_bias in 3
do

for lora_warmup_lr in 1e-5 
do

for num_experts in 12
do
    for lora_lr in 5e-4
    do
        for router_lr in 1e-1
        do 
            for router_warmup_epochs in 5
            do
                for router_warmup_lr in 0
                do

                    python -m torch.distributed.launch --nproc_per_node=1 --use_env see_featmap_sim.py --data-path /dataset/ILSVRC2012 --gp \
                    --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
                    --output ./results/tmp\
                    --batch-size 128 --num_workers 5 --lora_rank 8\
                    --supernet_pretrained_path /home/data_jm/TAS-LORA/250215_AutoFormer_full_lora_rank_div_lstm_router_nn_embedding_same_rank_module_sep_expert_typ_init_subnet_specific_router_init_router_sgd_no_warmup_gap_linear_up_lr/results/train_pre_aug_from_autoformer/full_lora_rank_{8_8}_num_experts_{12}_router_lr_1e-1_warmup_epochs_5_warmup_lr_0_lora_lr_5e-4_lora_warmup_lr_{1e-5}_max_bias__450ep_pretrained_50ep_train/checkpoint.pth \
                    --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
                    --lora_lr $lora_lr --num_experts $num_experts --lora_warmup_lr $lora_warmup_lr --max_bias $max_bias
                done
            done
        done
    done
done
done
done

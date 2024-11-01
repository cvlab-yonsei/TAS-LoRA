
# for lora_lr in 5e-4
# do
#     for router_lr in 5e-4
#     do 
#         for router_warmup_epochs in 0
#         do
#             for router_warmup_lr in 0
#             do

#                 python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
#                 --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
#                 --output ./results/train/Autoformer_t_tas_full_lora_{2_32}_mlp_no_bias_rank_div_lstm_router_nn_embedding_bidirectional_no_bias_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_lora_lr_${lora_lr}_450ep_pretrained_50ep_train \
#                 --batch-size 128 --num_workers 5 --lora_ranks 2 4 8 16 32 \
#                 --supernet_pretrained_path ../autoformer_t_450ep.pth \
#                 --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
#                 --lora_lr $lora_lr

#             done
#         done
#     done
# done



# for lora_lr in 5e-4
# do
#     for router_lr in 5e-4
#     do 
#         for router_warmup_epochs in 0
#         do
#             for router_warmup_lr in 0
#             do

#                 python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
#                 --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
#                 --output ./results/train/Autoformer_t_tas_full_lora_{4_64}_mlp_no_bias_rank_div_lstm_router_nn_embedding_bidirectional_no_bias_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_lora_lr_${lora_lr}_450ep_pretrained_50ep_train \
#                 --batch-size 128 --num_workers 5 --lora_ranks 4 8 16 32 64 \
#                 --supernet_pretrained_path ../autoformer_t_450ep.pth \
#                 --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
#                 --lora_lr $lora_lr

#             done
#         done
#     done
# done
    

# for lora_lr in 5e-4
# do
#     for router_lr in 5e-4
#     do 
#         for router_warmup_epochs in 0
#         do
#             for router_warmup_lr in 0
#             do

#                 python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
#                 --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
#                 --output ./results/train/Autoformer_t_tas_full_lora_{8_128}_mlp_no_bias_rank_div_lstm_router_nn_embedding_bidirectional_no_bias_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_lora_lr_${lora_lr}_450ep_pretrained_50ep_train \
#                 --batch-size 128 --num_workers 5 --lora_ranks 8 16 32 64 128 \
#                 --supernet_pretrained_path ../autoformer_t_450ep.pth \
#                 --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
#                 --lora_lr $lora_lr

#             done
#         done
#     done
# done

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
                --output ./results/tmp/tmp \
                --batch-size 128 --num_workers 5 --lora_ranks 8 16 32 64 128 \
                --supernet_pretrained_path ../autoformer_t_450ep.pth \
                --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
                --lora_lr $lora_lr

            done
        done
    done
done
    
    

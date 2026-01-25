

# python -m torch.distributed.launch --nproc_per_node=1 --use_env merge_weights_small.py --data-path /dataset/ILSVRC2012 --gp \
# --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-S.yaml --epochs 50 --warmup-epochs 0 \
# --output ./results/tmp \
# --batch-size 1 --num_workers 5 --lora_rank 8 --num_experts 27 \
# --supernet_pretrained_path /home/data_jm/TAS-LORA/250218_AutoFormer_full_lora_rank_div_lstm_router_nn_embedding_same_rank_module_sep_expert_typ_init_subnet_specific_router_init_router_sgd_no_warmup_gap_linear_up_lr_include_classifier/results/train_reproduced_prenas2_aug/full_lora_rank_{8}_num_experts_{27}_router_lr_1e-1_warmup_epochs_5_warmup_lr_0_lora_lr_5e-4_lora_warmup_lr_{1e-5}_max_bias_3_450ep_pretrained_50ep_train/checkpoint.pth  \
# --router_warmup_epochs -1




python -m torch.distributed.launch --nproc_per_node=1 --use_env merge_weights_tiny.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode retrain --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./results/tmp \
--batch-size 1 --num_workers 5 --lora_rank 8 --num_experts 12 \
--supernet_pretrained_path /home/data_jm/TAS-LORA/250218_AutoFormer_full_lora_rank_div_lstm_router_nn_embedding_same_rank_module_sep_expert_typ_init_subnet_specific_router_init_router_sgd_no_warmup_gap_linear_up_lr_include_classifier/our_model.pth \
--router_warmup_epochs -1


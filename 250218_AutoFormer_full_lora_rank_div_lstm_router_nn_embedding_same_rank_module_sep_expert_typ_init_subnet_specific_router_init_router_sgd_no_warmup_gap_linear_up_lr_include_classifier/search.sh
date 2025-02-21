#!/bin/bash

# 기본 명령어 설정
BASE_CMD="python -m torch.distributed.launch --nproc_per_node=4 --use_env evolution.py \
    --data-path /dataset/ILSVRC2012 --gp --change_qk --relative_position --dist-eval \
    --cfg ./experiments/supernet/supernet-T.yaml --resume results/train_pre_aug_from_autoformer/full_lora_rank_{8_8}_num_experts_{12}_router_lr_1e-1_warmup_epochs_5_warmup_lr_0_lora_lr_5e-4_lora_warmup_lr_{1e-5}_max_bias_3_450ep_pretrained_50ep_train/checkpoint.pth --data-set EVO_IMNET"

# 실험할 param limit 범위 설정
LOWER_LIMIT=5.5
UPPER_LIMIT=9.0
STEP=0.5

# 반복 실행
current_min=$LOWER_LIMIT
current_max=$(echo "$LOWER_LIMIT + $STEP" | bc)

while (( $(echo "$current_max <= $UPPER_LIMIT" | bc -l) )); do
    OUTPUT_DIR="search/tas-lora/param_${current_max}"
    CMD="$BASE_CMD --min-param-limits $current_min --param-limits $current_max --output_dir $OUTPUT_DIR"
    echo "Running: $CMD"
    eval $CMD
    current_min=$current_max
    current_max=$(echo "$current_max + $STEP" | bc)
done

#!/bin/bash

# 기본 명령어 설정
BASE_CMD="python -m torch.distributed.launch --nproc_per_node=4 --use_env evolution.py \
    --data-path /dataset/ILSVRC2012 --gp --change_qk --relative_position --dist-eval \
    --cfg ./experiments/supernet/supernet-T.yaml --resume ../autoformer_finetune.pth --data-set EVO_IMNET"

# 실험할 param limit 범위 설정
LOWER_LIMIT=5.5
UPPER_LIMIT=9.0
STEP=0.5

# 반복 실행
current_min=$LOWER_LIMIT
current_max=$(echo "$LOWER_LIMIT + $STEP" | bc)

while (( $(echo "$current_max <= $UPPER_LIMIT" | bc -l) )); do
    OUTPUT_DIR="search_finetune/param_${current_max}"
    CMD="$BASE_CMD --min-param-limits $current_min --param-limits $current_max --output_dir $OUTPUT_DIR"
    echo "Running: $CMD"
    eval $CMD
    current_min=$current_max
    current_max=$(echo "$current_max + $STEP" | bc)
done

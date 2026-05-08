#!/bin/bash
# TAS-LoRA: Evolutionary architecture search

NUM_GPUS=4
DATA_PATH=/dataset/ILSVRC2012
CHECKPOINT=./results/tas-lora-tiny/checkpoint.pth

# Search range
LOWER_LIMIT=5.5
UPPER_LIMIT=9.0
STEP=0.5

current_min=$LOWER_LIMIT
current_max=$(echo "$LOWER_LIMIT + $STEP" | bc)

while (( $(echo "$current_max <= $UPPER_LIMIT" | bc -l) )); do
    OUTPUT_DIR="search/tas-lora/param_${current_max}"

    python -m torch.distributed.launch --nproc_per_node=$NUM_GPUS --use_env evolution.py \
        --data-path $DATA_PATH \
        --gp --change_qkv --relative_position --dist-eval \
        --cfg ./experiments/supernet/supernet-T.yaml \
        --resume $CHECKPOINT \
        --data-set EVO_IMNET \
        --num_experts 12 --lora_rank 8 --max_bias 3 \
        --min-param-limits $current_min \
        --param-limits $current_max \
        --output_dir $OUTPUT_DIR

    echo "Completed search for param_limits=${current_max}"
    current_min=$current_max
    current_max=$(echo "$current_max + $STEP" | bc)
done

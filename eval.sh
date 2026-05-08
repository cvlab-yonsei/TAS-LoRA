#!/bin/bash
# TAS-LoRA: Evaluate specific sub-network architectures

NUM_GPUS=1
DATA_PATH=/dataset/ILSVRC2012
CHECKPOINT=./results/tas-lora-tiny/checkpoint.pth

python -m torch.distributed.launch --nproc_per_node=$NUM_GPUS --use_env evaluate_subnets.py \
    --data-path $DATA_PATH \
    --gp --change_qkv --relative_position --dist-eval \
    --cfg ./experiments/supernet/supernet-T.yaml \
    --resume $CHECKPOINT \
    --num_experts 12 --lora_rank 8 --max_bias 3

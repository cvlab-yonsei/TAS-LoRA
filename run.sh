#!/bin/bash
# TAS-LoRA: Supernet training with Mixture of LoRA experts and Router

NUM_GPUS=4
DATA_PATH=/dataset/ILSVRC2012
PRETRAINED_PATH=./autoformer_t_450ep.pth
OUTPUT_DIR=./results/tas-lora-tiny

python -m torch.distributed.launch --nproc_per_node=$NUM_GPUS --use_env supernet_train.py \
    --data-path $DATA_PATH \
    --gp --change_qkv --relative_position \
    --mode super --dist-eval \
    --cfg ./experiments/supernet/supernet-T.yaml \
    --epochs 50 --warmup-epochs 0 \
    --batch-size 128 --num_workers 5 \
    --supernet_pretrained_path $PRETRAINED_PATH \
    --lora_rank 8 --num_experts 12 \
    --lora_lr 5e-4 --lora_warmup_lr 1e-5 \
    --router_lr 1e-1 --router_warmup_epochs 0 --router_warmup_lr 0 \
    --max_bias 3 \
    --output $OUTPUT_DIR

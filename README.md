# TAS-LoRA

Pytorch implementation of **TAS-LoRA: Task-Aware Supernet Training with Mixture of Low-Rank Adaptation Experts**

<!-- [Project Page]() | [arXiv]() -->

## Overview

TAS-LoRA introduces a parameter-efficient approach to neural architecture search (NAS) supernet training by combining:
- **Mixture of LoRA Experts**: Multiple low-rank adaptation matrices per layer, blended via learned routing weights
- **Architecture-Aware Router**: An LSTM-based router that generates expert blending weights conditioned on the sampled sub-network architecture
- **Evolutionary Search**: Post-training search for optimal architectures under parameter constraints

The supernet backbone is frozen during training — only the LoRA experts and the router are trained, significantly reducing the training cost.

## Requirements

```
torch==1.7.1+cu110
torchvision==0.2.1
timm==0.3.2
numpy==1.23.1
protobuf==3.20.0
easydict
PyYAML
pillow
tensorboard
```

Install dependencies:
```bash
pip install torch==1.7.1+cu110 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
```

## Dataset

We use ImageNet (ILSVRC2012). Set the `--data-path` argument to your ImageNet root directory containing `train/` and `val/` folders.

## Getting Started

### 1. Training

Train the TAS-LoRA supernet with frozen pretrained weights + LoRA experts + Router:

```bash
python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py \
    --data-path /path/to/imagenet \
    --gp --change_qkv --relative_position \
    --mode super --dist-eval \
    --cfg ./experiments/supernet/supernet-T.yaml \
    --epochs 50 --warmup-epochs 0 \
    --batch-size 128 --num_workers 5 \
    --supernet_pretrained_path /path/to/autoformer_t_450ep.pth \
    --lora_rank 8 --num_experts 12 \
    --lora_lr 5e-4 --lora_warmup_lr 1e-5 \
    --router_lr 1e-1 --router_warmup_epochs 0 --router_warmup_lr 0 \
    --max_bias 3 \
    --output ./results/tas-lora-tiny
```

Or simply run:
```bash
bash run.sh
```

### 2. Evolutionary Search

After training, search for optimal sub-network architectures under different parameter budgets:

```bash
python -m torch.distributed.launch --nproc_per_node=4 --use_env evolution.py \
    --data-path /path/to/imagenet \
    --gp --change_qkv --relative_position --dist-eval \
    --cfg ./experiments/supernet/supernet-T.yaml \
    --resume ./results/tas-lora-tiny/checkpoint.pth \
    --data-set EVO_IMNET \
    --num_experts 12 --lora_rank 8 --max_bias 3 \
    --min-param-limits 5.5 --param-limits 6.0 \
    --output_dir ./search/tas-lora/param_6.0
```

Or run the full search sweep:
```bash
bash search.sh
```

### 3. Evaluation

Evaluate specific sub-network architectures:

```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env evaluate_subnets.py \
    --data-path /path/to/imagenet \
    --gp --change_qkv --relative_position --dist-eval \
    --cfg ./experiments/supernet/supernet-T.yaml \
    --resume ./results/tas-lora-tiny/checkpoint.pth \
    --num_experts 12 --lora_rank 8 --max_bias 3
```

You can also provide custom candidate architectures via a JSON file:
```bash
python -m torch.distributed.launch --nproc_per_node=1 --use_env evaluate_subnets.py \
    ... \
    --candidates ./candidates.json
```

Or simply run:
```bash
bash eval.sh
```

## Project Structure

```
.
├── supernet_train.py          # Main training script
├── supernet_engine.py         # Training and evaluation engine
├── evolution.py               # Evolutionary architecture search
├── evaluate_subnets.py        # Sub-network evaluation
├── model/
│   ├── supernet_transformer.py   # Vision Transformer supernet
│   ├── lora_utils.py             # Shared LoRA utilities
│   ├── utils.py                  # Model utilities
│   └── module/
│       ├── MoeLORA_layer_for_linear.py  # MoE-LoRA for linear layers
│       ├── MoeLORA_layer_for_qkv.py     # MoE-LoRA for QKV projections
│       ├── router.py                     # Architecture-aware router
│       ├── Linear_super.py              # Supernet linear layer
│       ├── multihead_super.py           # Supernet attention
│       ├── qkv_super.py                 # Supernet QKV projection
│       ├── embedding_super.py           # Supernet patch embedding
│       └── layernorm_super.py           # Supernet layer norm
├── lib/                       # Utility libraries
├── timm/                      # PyTorch Image Models (timm 0.3.2)
├── experiments/               # YAML configuration files
│   ├── supernet/supernet-T.yaml
│   └── subnet/AutoFormer-T.yaml
├── run.sh                     # Training script
├── search.sh                  # Search script
└── eval.sh                    # Evaluation script
```

## Citation

```bibtex
@article{tasloRA2025,
  title={TAS-LoRA: Task-Aware Supernet Training with Mixture of Low-Rank Adaptation Experts},
  author={},
  journal={},
  year={2025}
}
```

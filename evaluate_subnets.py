"""Evaluate specific sub-network architectures from a trained TAS-LoRA checkpoint."""
import argparse
import json
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from lib.datasets import build_dataset
from lib import utils
from lib.config import cfg, update_config_from_file
from supernet_engine import evaluate_lora
from model.supernet_transformer import Vision_TransformerSuper
from model.module.router import Router
from model.lora_utils import replace_with_lora, decode_cand_tuple


def get_args_parser():
    parser = argparse.ArgumentParser('TAS-LoRA subnet evaluation', add_help=False)
    parser.add_argument('--batch-size', default=256, type=int)
    parser.add_argument('--cfg', help='experiment configure file name', required=True, type=str)

    # Model parameters
    parser.add_argument('--relative_position', action='store_true')
    parser.add_argument('--max_relative_position', type=int, default=14)
    parser.add_argument('--gp', action='store_true')
    parser.add_argument('--change_qkv', action='store_true')
    parser.add_argument('--input-size', default=224, type=int)
    parser.add_argument('--patch_size', default=16, type=int)
    parser.add_argument('--drop', type=float, default=0.0)
    parser.add_argument('--drop-path', type=float, default=0.1)
    parser.add_argument('--no_abs_pos', action='store_true')

    # Checkpoint
    parser.add_argument('--resume', required=True, help='path to checkpoint')

    # LoRA / Router parameters
    parser.add_argument('--num_experts', type=int, default=12)
    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--max_bias', type=float, default=3.0)

    # Candidates: JSON file with list of architecture tuples, or inline
    parser.add_argument('--candidates', type=str, default='',
                        help='Path to JSON file containing candidate architecture tuples')

    # Dataset parameters
    parser.add_argument('--data-path', default='./data/imagenet/', type=str)
    parser.add_argument('--data-set', default='IMNET', choices=['CIFAR', 'IMNET', 'INAT', 'INAT19'], type=str)
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin-mem', action='store_true')
    parser.set_defaults(pin_mem=True)

    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=0, type=int)

    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--no-amp', action='store_false', dest='amp')
    parser.set_defaults(amp=True)

    # Distributed
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='tcp://127.0.0.1:23456')
    parser.add_argument('--dist-eval', action='store_true', default=False)

    return parser


# Default candidate architectures for the Tiny search space
DEFAULT_CANDIDATES = [
    (12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 192),
    (12, 4, 4, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 192),
]


def main(args):
    update_config_from_file(args.cfg)
    utils.init_distributed_mode(args)

    device = torch.device(args.device)

    args.router_warmup_epochs = -1

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(args.seed)
    cudnn.benchmark = True

    dataset_val, args.nb_classes = build_dataset(is_train=False, args=args)

    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        if args.dist_eval:
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=int(2 * args.batch_size),
        sampler=sampler_val, num_workers=args.num_workers,
        pin_memory=args.pin_mem, drop_last=False)

    # Build model
    print("Creating SuperVisionTransformer")
    model = Vision_TransformerSuper(
        img_size=args.input_size, patch_size=args.patch_size,
        embed_dim=cfg.SUPERNET.EMBED_DIM, depth=cfg.SUPERNET.DEPTH,
        num_heads=cfg.SUPERNET.NUM_HEADS, mlp_ratio=cfg.SUPERNET.MLP_RATIO,
        qkv_bias=True, drop_rate=args.drop, drop_path_rate=args.drop_path,
        gp=args.gp, num_classes=args.nb_classes,
        max_relative_position=args.max_relative_position,
        relative_position=args.relative_position,
        change_qkv=args.change_qkv, abs_pos=not args.no_abs_pos)

    model.to(device)

    # Create Router
    Router_gate = Router(
        embedding_dim=64, hidden_dim=128,
        num_experts=args.num_experts, num_blocks=cfg.SUPERNET.DEPTH,
        max_bias=args.max_bias).to(device)

    # Add LoRA layers
    lora_ranks = [args.lora_rank] * args.num_experts
    replace_with_lora(model, rank=lora_ranks)
    model = model.to(device)

    # Load checkpoint
    checkpoint = torch.load(args.resume, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    Router_gate.load_state_dict(checkpoint['Router'])
    print("Loaded checkpoint from: {}".format(args.resume))

    choices = {
        'num_heads': cfg.SEARCH_SPACE.NUM_HEADS,
        'mlp_ratio': cfg.SEARCH_SPACE.MLP_RATIO,
        'embed_dim': cfg.SEARCH_SPACE.EMBED_DIM,
        'depth': cfg.SEARCH_SPACE.DEPTH,
    }

    # Load candidates
    if args.candidates:
        with open(args.candidates, 'r') as f:
            candidates = [tuple(c) for c in json.load(f)]
    else:
        candidates = DEFAULT_CANDIDATES

    # Evaluate each candidate
    print(f"\nEvaluating {len(candidates)} candidate architectures\n")
    for i, cand in enumerate(candidates):
        depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
        sampled_config = {
            'layer_num': depth,
            'mlp_ratio': mlp_ratio,
            'num_heads': num_heads,
            'embed_dim': [embed_dim] * depth,
        }

        test_stats = evaluate_lora(
            data_loader_val, model, device, amp=args.amp,
            choices=choices, mode='retrain', retrain_config=sampled_config,
            Router=Router_gate, args=args)

        print(f"Subnet {i}: Acc@1 = {test_stats['acc1']:.2f}%, "
              f"Acc@5 = {test_stats['acc5']:.2f}%, "
              f"depth = {depth}, embed_dim = {embed_dim}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('TAS-LoRA subnet evaluation', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)

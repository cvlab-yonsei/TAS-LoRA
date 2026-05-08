import argparse
import datetime
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
import json
import yaml
from pathlib import Path

from timm.data import Mixup
from timm.models import create_model
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.scheduler import create_scheduler
from timm.optim import create_optimizer
from timm.utils import NativeScaler

from lib.datasets import build_dataset
from lib.samplers import RASampler
from lib import utils
from lib.config import cfg, update_config_from_file

from model.supernet_transformer import Vision_TransformerSuper
from model.module.MoeLORA_layer_for_linear import MixtureOfLoRA_for_linear
from model.module.MoeLORA_layer_for_qkv import MixtureOfLoRA_for_qkv
from model.module.router import Router
from model.lora_utils import replace_with_lora

from supernet_engine import (
    train_one_epoch_lora, evaluate, evaluate_lora, evaluate_lora_6archs,
)

import os
from types import SimpleNamespace
from torch.utils.tensorboard import SummaryWriter


def get_args_parser():
    parser = argparse.ArgumentParser('TAS-LoRA training and evaluation script', add_help=False)
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--epochs', default=300, type=int)
    parser.add_argument('--cfg', help='experiment configure file name', required=True, type=str)

    # Custom parameters
    parser.add_argument('--platform', default='pai', type=str, choices=['itp', 'pai', 'aml'])
    parser.add_argument('--teacher_model', default='', type=str)
    parser.add_argument('--relative_position', action='store_true')
    parser.add_argument('--gp', action='store_true')
    parser.add_argument('--change_qkv', action='store_true')
    parser.add_argument('--max_relative_position', type=int, default=14)

    # Model parameters
    parser.add_argument('--model', default='', type=str, metavar='MODEL')
    parser.add_argument('--mode', type=str, default='super', choices=['super', 'retrain'])
    parser.add_argument('--input-size', default=224, type=int)
    parser.add_argument('--patch_size', default=16, type=int)

    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT')
    parser.add_argument('--drop-path', type=float, default=0.1, metavar='PCT')
    parser.add_argument('--drop-block', type=float, default=None, metavar='PCT')

    parser.add_argument('--model-ema', action='store_true')
    parser.add_argument('--no-model-ema', action='store_false', dest='model_ema')
    parser.add_argument('--model-ema-decay', type=float, default=0.99996)
    parser.add_argument('--model-ema-force-cpu', action='store_true', default=False)
    parser.add_argument('--rpe_type', type=str, default='bias', choices=['bias', 'direct'])
    parser.add_argument('--post_norm', action='store_true')
    parser.add_argument('--no_abs_pos', action='store_true')

    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER')
    parser.add_argument('--opt-eps', default=1e-8, type=float, metavar='EPSILON')
    parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA')
    parser.add_argument('--clip-grad', type=float, default=None, metavar='NORM')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M')
    parser.add_argument('--weight-decay', type=float, default=0.02)

    # Learning rate schedule parameters
    parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER')
    parser.add_argument('--lr', type=float, default=0, metavar='LR')
    parser.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct')
    parser.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT')
    parser.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV')
    parser.add_argument('--warmup-lr', type=float, default=1e-6, metavar='LR')
    parser.add_argument('--min-lr', type=float, default=1e-5, metavar='LR')
    parser.add_argument('--lr-power', type=float, default=1.0)

    parser.add_argument('--decay-epochs', type=float, default=30, metavar='N')
    parser.add_argument('--warmup-epochs', type=int, default=20, metavar='N')
    parser.add_argument('--cooldown-epochs', type=int, default=10, metavar='N')
    parser.add_argument('--patience-epochs', type=int, default=10, metavar='N')
    parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE')

    # Augmentation parameters
    parser.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT')
    parser.add_argument('--aa', type=str, default='rand-m9-n2-mstd0.5-inc1', metavar='NAME',
                        help='Use RandAugment policy "rand-m9-n2-mstd0.5-inc1".')
    parser.add_argument('--smoothing', type=float, default=0.1)
    parser.add_argument('--train-interpolation', type=str, default='bicubic')

    parser.add_argument('--repeated-aug', action='store_true')
    parser.add_argument('--no-repeated-aug', action='store_false', dest='repeated_aug')
    parser.set_defaults(repeated_aug=True)

    # Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT')
    parser.add_argument('--remode', type=str, default='pixel')
    parser.add_argument('--recount', type=int, default=1)
    parser.add_argument('--resplit', action='store_true', default=False)

    # Mixup params
    parser.add_argument('--mixup', type=float, default=0.0)
    parser.add_argument('--cutmix', type=float, default=0.0)
    parser.add_argument('--mixup-switch-prob', type=float, default=0.0)
    parser.add_argument('--cutmix-minmax', type=float, nargs='+', default=None)
    parser.add_argument('--mixup-prob', type=float, default=1.0)
    parser.add_argument('--mixup-mode', type=str, default='batch')

    # Dataset parameters
    parser.add_argument('--data-path', default='./data/imagenet/', type=str)
    parser.add_argument('--data-set', default='IMNET', choices=['CIFAR', 'IMNET', 'INAT', 'INAT19'], type=str)
    parser.add_argument('--inat-category', default='name',
                        choices=['kingdom', 'phylum', 'class', 'order', 'supercategory', 'family', 'genus', 'name'],
                        type=str)

    parser.add_argument('--output_dir', default='./')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--dist-eval', action='store_true', default=False)
    parser.add_argument('--pin-mem', action='store_true')
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # Distributed training parameters
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--dist_url', default='tcp://localhost:2040')

    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--no-amp', action='store_false', dest='amp')
    parser.set_defaults(amp=True)

    # LoRA / Router parameters
    parser.add_argument('--lora_lr', type=float, default=5e-4)
    parser.add_argument('--router_lr', type=float, default=5e-4)
    parser.add_argument('--router_warmup_epochs', type=int, default=0)
    parser.add_argument('--router_warmup_lr', type=float, default=1e-6)
    parser.add_argument('--lora_warmup_lr', type=float, default=1e-5)
    parser.add_argument('--lora_rank', type=int, default=4)
    parser.add_argument('--router_temp_max', type=float, default=1.0)
    parser.add_argument('--router_temp_min', type=float, default=1.0)
    parser.add_argument('--supernet_pretrained_path', type=str, default='')
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--num_experts', type=int, default=5)
    parser.add_argument('--max_bias', type=float, default=5.0)

    return parser


def add_lora_optimizer_scheduler_params(optimizer, model, args):
    """Add LoRA parameters to the optimizer and create a scheduler."""
    lora_params = []
    for name, module in model.named_modules():
        if isinstance(module, (MixtureOfLoRA_for_linear, MixtureOfLoRA_for_qkv)):
            for param_name, param in module.named_parameters():
                if 'original_layer' not in param_name:
                    lora_params.append(param)

    args.lora_lr = args.lora_lr * args.batch_size * utils.get_world_size() / 512.0
    args.router_lr = args.router_lr * args.batch_size * utils.get_world_size() / 512.0
    optimizer.add_param_group({'params': lora_params, 'lr': args.lora_lr})

    scheduler_cfg = SimpleNamespace(
        sched=args.sched, lr_noise=args.lr_noise,
        lr_noise_pct=args.lr_noise_pct, lr_noise_std=args.lr_noise_std,
        warmup_lr=args.lora_warmup_lr, min_lr=args.min_lr,
        lr_power=args.lr_power, decay_epochs=args.decay_epochs,
        warmup_epochs=args.router_warmup_epochs,
        cooldown_epochs=args.cooldown_epochs,
        patience_epochs=args.patience_epochs,
        decay_rate=args.decay_rate, seed=args.seed, epochs=args.epochs,
    )
    lora_scheduler, _ = create_scheduler(scheduler_cfg, optimizer)
    return lora_scheduler


def create_router_optimizer_and_scheduler(args, router):
    """Create a separate optimizer and scheduler for the Router."""
    router_optimizer_cfg = SimpleNamespace(
        opt='sgd', lr=args.router_lr, weight_decay=0.0,
        opt_betas=args.opt_betas, clip_grad=args.clip_grad,
        momentum=args.momentum, opt_eps=args.opt_eps,
    )
    router_optimizer = create_optimizer(router_optimizer_cfg, router)

    router_scheduler_cfg = SimpleNamespace(
        sched=args.sched, lr_noise=args.lr_noise,
        lr_noise_pct=args.lr_noise_pct, lr_noise_std=args.lr_noise_std,
        warmup_lr=args.router_warmup_lr, min_lr=args.min_lr,
        lr_power=args.lr_power, decay_epochs=args.decay_epochs,
        warmup_epochs=args.router_warmup_epochs,
        cooldown_epochs=args.cooldown_epochs,
        patience_epochs=args.patience_epochs,
        decay_rate=args.decay_rate, seed=args.seed, epochs=args.epochs,
    )
    router_scheduler, _ = create_scheduler(router_scheduler_cfg, router_optimizer)

    return router_optimizer, router_scheduler


def main(args):
    utils.init_distributed_mode(args)
    update_config_from_file(args.cfg)

    print(args)
    args_text = yaml.safe_dump(args.__dict__, default_flow_style=False)

    device = torch.device(args.device)

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    dataset_train, args.nb_classes = build_dataset(is_train=True, args=args)
    dataset_val, _ = build_dataset(is_train=False, args=args)

    if args.distributed:
        num_tasks = utils.get_world_size()
        global_rank = utils.get_rank()
        if args.repeated_aug:
            sampler_train = RASampler(dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        else:
            sampler_train = torch.utils.data.DistributedSampler(
                dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        sampler_train = torch.utils.data.RandomSampler(dataset_train)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=True)

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=int(2 * args.batch_size),
        sampler=sampler_val, num_workers=args.num_workers,
        pin_memory=args.pin_mem, drop_last=False)

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)

    print("Creating SuperVisionTransformer")
    print(cfg)
    model = Vision_TransformerSuper(
        img_size=args.input_size, patch_size=args.patch_size,
        embed_dim=cfg.SUPERNET.EMBED_DIM, depth=cfg.SUPERNET.DEPTH,
        num_heads=cfg.SUPERNET.NUM_HEADS, mlp_ratio=cfg.SUPERNET.MLP_RATIO,
        qkv_bias=True, drop_rate=args.drop, drop_path_rate=args.drop_path,
        gp=args.gp, num_classes=args.nb_classes,
        max_relative_position=args.max_relative_position,
        relative_position=args.relative_position,
        change_qkv=args.change_qkv, abs_pos=not args.no_abs_pos)

    choices = {
        'num_heads': cfg.SEARCH_SPACE.NUM_HEADS,
        'mlp_ratio': cfg.SEARCH_SPACE.MLP_RATIO,
        'embed_dim': cfg.SEARCH_SPACE.EMBED_DIM,
        'depth': cfg.SEARCH_SPACE.DEPTH,
    }

    model.to(device)

    if args.teacher_model:
        teacher_model = create_model(args.teacher_model, pretrained=True, num_classes=args.nb_classes)
        teacher_model.to(device)
        teacher_loss = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        teacher_model = None
        teacher_loss = None

    model_ema = None

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    linear_scaled_lr = args.lr * args.batch_size * utils.get_world_size() / 512.0
    args.lr = linear_scaled_lr
    optimizer = create_optimizer(args, model_without_ddp)
    loss_scaler = NativeScaler()

    if args.mixup > 0.:
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    writer = SummaryWriter(output_dir) if utils.get_rank() == 0 else None

    # Save config
    with open(output_dir / "config.yaml", 'w') as f:
        f.write(args_text)

    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])

    retrain_config = None
    if args.mode == 'retrain' and "RETRAIN" in cfg:
        retrain_config = {
            'layer_num': cfg.RETRAIN.DEPTH,
            'embed_dim': [cfg.RETRAIN.EMBED_DIM] * cfg.RETRAIN.DEPTH,
            'num_heads': cfg.RETRAIN.NUM_HEADS,
            'mlp_ratio': cfg.RETRAIN.MLP_RATIO,
        }

    if args.eval:
        test_stats = evaluate(data_loader_val, model, device, mode=args.mode, retrain_config=retrain_config)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        return

    print("Start training")
    start_time = time.time()
    max_accuracy = 0.0

    # Create Router
    Router_gate = Router(
        embedding_dim=64, hidden_dim=128,
        num_experts=args.num_experts, num_blocks=cfg.SUPERNET.DEPTH,
        max_bias=args.max_bias).to(device)

    # Load pretrained supernet weights and freeze
    ckpt = torch.load(args.supernet_pretrained_path, map_location='cpu')
    model_without_ddp.load_state_dict(ckpt['model'])
    for param in model.parameters():
        param.requires_grad = False

    # Add LoRA layers
    args.lora_ranks = [args.lora_rank] * args.num_experts
    replace_with_lora(model, rank=args.lora_ranks, has_ddp_wrapper=args.distributed)
    model = model.to(device)

    # Create optimizers and schedulers
    lr_scheduler = add_lora_optimizer_scheduler_params(optimizer, model, args)
    router_optimizer, router_scheduler = create_router_optimizer_and_scheduler(args, Router_gate)

    optimizers = [optimizer, router_optimizer]
    schedulers = [lr_scheduler, router_scheduler]

    # Initial evaluation
    evaluate_lora_6archs(
        data_loader_val, model, device, amp=args.amp, choices=choices,
        mode=args.mode, retrain_config=retrain_config,
        Router=Router_gate, T=1, writer=writer, args=args, epoch=0)

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        T, train_stats = train_one_epoch_lora(
            model, criterion, data_loader_train, optimizers, device, epoch,
            loss_scaler, args.clip_grad, model_ema, mixup_fn, amp=args.amp,
            teacher_model=teacher_model, teach_loss=teacher_loss,
            choices=choices, mode=args.mode, retrain_config=retrain_config,
            Router=Router_gate, writer=writer, args=args)

        if epoch < args.router_warmup_epochs:
            schedulers[0].step(epoch)
        else:
            for scheduler in schedulers:
                scheduler.step(epoch)

        if args.output_dir:
            checkpoint_path = output_dir / 'checkpoint.pth'
            utils.save_on_master({
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'epoch': epoch,
                'scaler': loss_scaler.state_dict(),
                'args': args,
                'Router': Router_gate.state_dict(),
            }, checkpoint_path)

        test_stats = evaluate_lora(
            data_loader_val, model, device, amp=args.amp, choices=choices,
            mode=args.mode, retrain_config=retrain_config,
            Router=Router_gate, T=T, epoch=epoch, args=args)

        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        max_accuracy = max(max_accuracy, test_stats["acc1"])
        print(f'Max accuracy: {max_accuracy:.2f}%')

        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            **{f'test_{k}': v for k, v in test_stats.items()},
            'epoch': epoch,
            'n_parameters': n_parameters,
        }

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

        evaluate_lora_6archs(
            data_loader_val, model, device, amp=args.amp, choices=choices,
            mode=args.mode, retrain_config=retrain_config,
            Router=Router_gate, T=T, writer=writer, args=args, epoch=epoch)

    total_time = time.time() - start_time
    print('Training time {}'.format(str(datetime.timedelta(seconds=int(total_time)))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('TAS-LoRA training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)

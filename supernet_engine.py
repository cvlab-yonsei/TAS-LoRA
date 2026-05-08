import math
import sys
from typing import Iterable, Optional

import torch
import numpy as np
import random

from timm.utils.model import unwrap_model
from timm.data import Mixup
from timm.utils import accuracy, ModelEma
from lib import utils
from model.lora_utils import decode_cand_tuple


def assign_groups(block_specs, num_modules):
    """Assign group IDs based on architecture specifications.

    Each unique (mlp_ratio_idx, num_heads_idx, embed_dim_idx) combination
    maps to a distinct group ID used by the Router for group-specific biases.

    Args:
        block_specs: Tensor of shape (1, num_blocks, 4).
        num_modules: Number of module types per block (typically 4).

    Returns:
        group_info: LongTensor of shape (num_blocks, num_modules).
    """
    block_specs = block_specs.squeeze(0)
    num_blocks = block_specs.shape[0]
    group_ids = torch.zeros(num_blocks, dtype=torch.long)
    for i in range(num_blocks):
        mlp_ratio_idx = block_specs[i, 0].item()
        num_heads_idx = block_specs[i, 1].item()
        embed_dim_idx = block_specs[i, 2].item()

        group_id = mlp_ratio_idx * 6 + num_heads_idx * 3 + embed_dim_idx
        group_ids[i] = group_id

    return group_ids.unsqueeze(1).expand(num_blocks, num_modules)


def preprocess_config(config, choices, device):
    """Convert sampled architecture config into router input indices.

    Args:
        config: Dict with keys 'layer_num', 'mlp_ratio', 'num_heads', 'embed_dim'.
        choices: Dict of available choices per dimension.
        device: Target device.

    Returns:
        router_input: LongTensor of shape (1, num_blocks, 4).
    """
    config['depth'] = [config['layer_num']] * config['layer_num']

    int_choices = {}
    for k, v in choices.items():
        int_choices[k] = {val: idx for idx, val in enumerate(v)}

    int_config = {}
    for key, value in config.items():
        if key != 'layer_num':
            int_config[key] = torch.LongTensor([int_choices[key][v] for v in value])

    router_input = torch.zeros(len(config['depth']), 4, dtype=torch.long, device=device)
    for i, key in enumerate(int_config):
        router_input[:, i] = int_config[key].clone()

    return router_input.unsqueeze(0)


def sample_configs(choices):
    """Randomly sample a sub-network architecture configuration."""
    depth = random.choice(choices['depth'])
    config = {
        'mlp_ratio': [random.choice(choices['mlp_ratio']) for _ in range(depth)],
        'num_heads': [random.choice(choices['num_heads']) for _ in range(depth)],
        'embed_dim': [random.choice(choices['embed_dim'])] * depth,
        'layer_num': depth,
    }
    return config


def _setup_lora_eval(model, config, choices, device, Router, T, epoch, args):
    """Shared setup for LoRA evaluation: set config and expert weights."""
    model_module = unwrap_model(model)
    model_module.set_sample_config(config=config)

    block_specs = preprocess_config(config, choices, device)
    group_info = assign_groups(block_specs, 4)

    warmup = epoch < args.router_warmup_epochs
    expert_weights = Router(block_specs, T, group_info, warmup=warmup)
    for exp in expert_weights:
        exp.to(device, non_blocking=True)
    model_module.set_expert_weights(expert_weights)

    return model_module


def train_one_epoch_lora(
    model: torch.nn.Module, criterion: torch.nn.Module,
    data_loader: Iterable, optimizers,
    device: torch.device, epoch: int, loss_scaler,
    max_norm: float = 0,
    model_ema: Optional[ModelEma] = None,
    mixup_fn: Optional[Mixup] = None,
    amp: bool = True,
    teacher_model: torch.nn.Module = None,
    teach_loss: torch.nn.Module = None,
    choices=None, mode='super', retrain_config=None,
    Router=None, writer=None, args=None,
):
    model.train()
    criterion.train()
    Router.train()

    random.seed(epoch)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr0', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('lr1', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    T_min = args.router_temp_min
    T_max = args.router_temp_max

    if mode == 'retrain':
        config = retrain_config
        model_module = unwrap_model(model)
        print(config)
        model_module.set_sample_config(config=config)

    _iter = 0
    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        curr_iter = epoch * len(data_loader) + _iter

        # Linear temperature schedule: T_max at the beginning, T_min at the end
        T = T_max - (T_max - T_min) * curr_iter / (args.epochs * len(data_loader))

        if mode == 'super':
            config = sample_configs(choices=choices)
            model_module = unwrap_model(model)
            model_module.set_sample_config(config=config)

            block_specs = preprocess_config(config, choices, device)
            group_info = assign_groups(block_specs, 4)

            warmup = epoch < args.router_warmup_epochs
            expert_weights = Router(block_specs, T, group_info, warmup=warmup)
            for exp in expert_weights:
                exp.to(device, non_blocking=True)
            model_module.set_expert_weights(expert_weights)

            # Log expert weights periodically
            if curr_iter % 100 == 0 and writer is not None:
                expert_weights_for_module, expert_weights_for_classifier = expert_weights
                layer_num = expert_weights_for_module.size(2)
                num_experts = expert_weights_for_module.size(3)
                module_names = ["attn.proj", "attn.qkv", "fc1", "fc2"]
                for block_idx in range(layer_num):
                    for expert_idx in range(num_experts):
                        for mi, mname in enumerate(module_names):
                            writer.add_scalar(
                                f"module.blocks.{block_idx}.{mname}/expert_{expert_idx}_moe_weight",
                                expert_weights_for_module[0, mi, block_idx, expert_idx],
                                curr_iter)
                for expert_idx in range(num_experts):
                    writer.add_scalar(
                        f'block_classifier/expert_{expert_idx}_moe_weight',
                        expert_weights_for_classifier[0, 0, expert_idx], curr_iter)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        if amp:
            with torch.cuda.amp.autocast():
                if teacher_model:
                    with torch.no_grad():
                        teach_output = teacher_model(samples)
                    _, teacher_label = teach_output.topk(1, 1, True, True)
                    outputs = model(samples)
                    loss = 0.5 * criterion(outputs, targets) + 0.5 * teach_loss(outputs, teacher_label.squeeze())
                else:
                    outputs = model(samples)
                    loss = criterion(outputs, targets)
        else:
            outputs = model(samples)
            if teacher_model:
                with torch.no_grad():
                    teach_output = teacher_model(samples)
                _, teacher_label = teach_output.topk(1, 1, True, True)
                loss = 0.5 * criterion(outputs, targets) + 0.5 * teach_loss(outputs, teacher_label.squeeze())
            else:
                loss = criterion(outputs, targets)

        loss_value = loss.item()

        if curr_iter % 100 == 0 and writer is not None:
            writer.add_scalar('loss/loss', loss_value, curr_iter)

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        # Optimizer step: during router warmup only update LoRA, afterwards update both
        if epoch < args.router_warmup_epochs:
            optimizers[0].zero_grad()
        else:
            for optimizer in optimizers:
                optimizer.zero_grad()

        if amp:
            if epoch < args.router_warmup_epochs:
                params = list(model.parameters())
                is_second_order = hasattr(optimizers[0], 'is_second_order') and optimizers[0].is_second_order
                loss_scaler(loss, optimizers[0], clip_grad=max_norm,
                            parameters=params, create_graph=is_second_order)
            else:
                params = list(model.parameters()) + list(Router.parameters())
                is_second_order = hasattr(optimizers[0], 'is_second_order') and optimizers[0].is_second_order
                loss_scaler(loss, optimizers, clip_grad=max_norm,
                            parameters=params, create_graph=is_second_order)
        else:
            loss.backward()
            if epoch < args.router_warmup_epochs:
                optimizers[0].step()
            else:
                for optimizer in optimizers:
                    optimizer.step()

        torch.cuda.synchronize()
        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr0=optimizers[0].param_groups[0]["lr"])
        metric_logger.update(lr1=optimizers[1].param_groups[0]["lr"])

        _iter += 1

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return T, {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None):
    criterion = torch.nn.CrossEntropyLoss()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    model.eval()

    if mode == 'super':
        config = sample_configs(choices=choices)
    else:
        config = retrain_config
    model_module = unwrap_model(model)
    model_module.set_sample_config(config=config)

    print("sampled model config: {}".format(config))
    print("sampled model parameters: {}".format(model_module.get_sampled_params_numel(config)))

    for images, target in metric_logger.log_every(data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if amp:
            with torch.cuda.amp.autocast():
                output = model(images)
                loss = criterion(output, target)
        else:
            output = model(images)
            loss = criterion(output, target)

        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_lora(data_loader, model, device, amp=True, choices=None, mode='super',
                  retrain_config=None, Router=None, T=1, epoch=0, args=None):
    criterion = torch.nn.CrossEntropyLoss()
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    model.eval()
    Router.eval()

    config = retrain_config if mode == 'retrain' else sample_configs(choices=choices)
    _setup_lora_eval(model, config, choices, device, Router, T, epoch, args)

    print("sampled model config: {}".format(config))
    model_module = unwrap_model(model)
    print("sampled model parameters: {}".format(model_module.get_sampled_params_numel(config)))

    for images, target in metric_logger.log_every(data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if amp:
            with torch.cuda.amp.autocast():
                output = model(images)
                loss = criterion(output, target)
        else:
            output = model(images)
            loss = criterion(output, target)

        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_lora_6archs(data_loader, model, device, amp=True, choices=None, mode='super',
                         retrain_config=None, Router=None, T=1, writer=None, args=None, epoch=0):
    """Evaluate a fixed set of representative sub-network architectures."""
    cands = [
        (12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 192),
        (12, 4, 4, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 192),
    ]

    for i, cand in enumerate(cands):
        depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
        sampled_config = {
            'layer_num': depth,
            'mlp_ratio': mlp_ratio,
            'num_heads': num_heads,
            'embed_dim': [embed_dim] * depth,
        }
        test_stats = evaluate_lora(
            data_loader, model, device, amp=args.amp, choices=choices,
            mode='retrain', retrain_config=sampled_config,
            Router=Router, T=T, epoch=epoch, args=args)

        if writer is not None:
            writer.add_scalar('subnet_accs/S{}'.format(i), test_stats['acc1'], epoch)
        print('subnet {}: {}%'.format(i, test_stats['acc1']))

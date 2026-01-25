import math
import sys
from typing import Iterable, Optional
from timm.utils.model import unwrap_model
import torch
import numpy as np

from timm.data import Mixup
from timm.utils import accuracy, ModelEma
from lib import utils
import random
import time
import seaborn as sns
import matplotlib.pyplot as plt
from model.module.MoeLORA_layer_for_linear import MixtureOfLoRA_for_linear
from model.module.MoeLORA_layer_for_qkv import MixtureOfLoRA_for_qkv
import torch.nn.functional as F

def assign_groups(block_specs, num_modules):
    block_specs = block_specs.squeeze(0)
    num_blocks = block_specs.shape[0]
    group_ids = torch.zeros(num_blocks, dtype=torch.long)
    for i in range(num_blocks):
        mlp_ratio_idx = block_specs[i, 0].item()
        num_heads_idx = block_specs[i, 1].item()
        embed_dim_idx = block_specs[i, 2].item()

        assert mlp_ratio_idx in (0,1), f"mlp_ratio_idx must be 0 or 1, got {mlp_ratio_idx}"
        assert num_heads_idx  in (0,1), f"num_heads_idx  must be 0 or 1, got {num_heads_idx}"
        assert embed_dim_idx  in (0,1,2), f"embed_dim_idx must be 0/1/2, got {embed_dim_idx}"

        group_id = mlp_ratio_idx*6 + num_heads_idx*3 + embed_dim_idx
        group_ids[i] = group_id

    # (num_blocks,) => (num_blocks, num_modules)
    group_info = group_ids.unsqueeze(1).expand(num_blocks, num_modules)
    return group_info



def preprocess_config(config, choices, device):
    # 평균과 표준편차 계산
    # choices['layer_num'] = choices['depth']
    means = {key: np.min(value) for key, value in choices.items()}
    stds = {key: np.std(value) for key, value in choices.items()}

    config['depth'] = [config['layer_num']] * config['layer_num']

    int_choices = {}
    for k, v in choices.items():
        index_dict = {value_: idx for idx, value_ in enumerate(v)}
        int_choices[k] = index_dict

    # config 값을 normalize하고 길이 14로 패딩
    int_config = {}
    for key, value in config.items():
        if key != 'layer_num':
            int_config[key] = torch.LongTensor([int_choices[key][v] for v in value])


    # torch.tensor로 변환하고 cuda로 올리기
    # tensor_config = [{key: torch.tensor(value, dtype=torch.float32).to(device, non_blocking=True) for key, value in normalized_config.items()}]

    # tensor_config = []
    router_input = torch.zeros(len(config['depth']), 4, dtype=torch.long).to(device, non_blocking=True)

    i = 0
    for key, value in int_config.items():
        router_input[:, i] = torch.tensor(value).clone()
        i += 1

    router_input = router_input.unsqueeze(0)
    # print(router_input.shape)
    # print(config)
    # print(int_config)

    return router_input

def sample_configs(choices):

    config = {}
    dimensions = ['mlp_ratio', 'num_heads']
    depth = random.choice(choices['depth'])
    for dimension in dimensions:
        config[dimension] = [random.choice(choices[dimension]) for _ in range(depth)]

    config['embed_dim'] = [random.choice(choices['embed_dim'])]*depth

    config['layer_num'] = depth
    return config


def train_one_epoch_lora(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizers,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,
                    amp: bool = True, teacher_model: torch.nn.Module = None,
                    teach_loss: torch.nn.Module = None, choices=None, mode='super', retrain_config=None, Router = None, writer = None, args = None):
    
    model.train()
    criterion.train()
    Router.train()

    # set random seed
    random.seed(epoch)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr0', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('lr1', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    args.T_min = args.router_temp_min
    args.T_max = args.router_temp_max

    if mode == 'retrain':
        config = retrain_config
        model_module = unwrap_model(model)
        print(config)
        model_module.set_sample_config(config=config)
        print(model_module.get_sampled_params_numel(config))
    
    _iter = 0
    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        curr_iter = epoch * len(data_loader) + _iter

        # T_max at the beginning and T_min at the end
        T = args.T_max - (args.T_max - args.T_min) * curr_iter / (args.epochs * len(data_loader))

        # sample random config
        if mode == 'super':
            # print(choices)
            config = sample_configs(choices=choices)
            model_module = unwrap_model(model)
            # print(config)
            model_module.set_sample_config(config=config)
            
            block_specs = preprocess_config(config, choices, device)
            group_info = assign_groups(block_specs, 4)

            if epoch < args.router_warmup_epochs:
                expert_weights = Router(block_specs, T, group_info, warmup=True)
            else:
                expert_weights = Router(block_specs, T, group_info, warmup=False)

                
            for exp in expert_weights:
                exp.to(device, non_blocking=True)
            model_module.set_expert_weights(expert_weights)

            if curr_iter % 100 == 0 and writer is not None:
                expert_weights_for_module, expert_weights_for_classifier = expert_weights
                layer_num = expert_weights_for_module.size(2)
                num_experts = expert_weights_for_module.size(3)
                for block_idx in range(layer_num):
                    for expert_idx in range(num_experts):
                        module_names = ["attn.proj", "attn.qkv", "fc1", "fc2"]
                        for i in range(len(module_names)):
                            save_name = f"module.blocks.{block_idx}.{module_names[i]}/expert_{expert_idx}_moe_weight"
                            writer.add_scalar(save_name, expert_weights_for_module[0, i, block_idx, expert_idx], curr_iter)

                for expert_idx in range(num_experts):
                    writer.add_scalar('block_classifier/expert_{}_moe_weight'.format(expert_idx), expert_weights_for_classifier[0, 0, expert_idx], curr_iter)


        elif mode == 'retrain':
            config = retrain_config
            model_module = unwrap_model(model)
            model_module.set_sample_config(config=config)

            block_specs = preprocess_config(config, choices, device)
            group_info = assign_groups(block_specs, 4)

            if epoch < args.router_warmup_epochs:
                expert_weights = Router(block_specs, T, group_info, warmup=True)
            else:
                expert_weights = Router(block_specs, T, group_info, warmup=False)

                
            for exp in expert_weights:
                exp.to(device, non_blocking=True)
            model_module.set_expert_weights(expert_weights)
            
        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)
        if amp:
            with torch.cuda.amp.autocast():
                if teacher_model:
                    with torch.no_grad():
                        teach_output = teacher_model(samples)
                    _, teacher_label = teach_output.topk(1, 1, True, True)
                    outputs = model(samples)
                    loss_cls = 1/2 * criterion(outputs, targets) + 1/2 * teach_loss(outputs, teacher_label.squeeze())
                else:
                    outputs = model(samples)
                    loss_cls = criterion(outputs, targets)
        else:
            outputs = model(samples)
            if teacher_model:
                with torch.no_grad():
                    teach_output = teacher_model(samples)
                _, teacher_label = teach_output.topk(1, 1, True, True)
                loss_cls = 1 / 2 * criterion(outputs, targets) + 1 / 2 * teach_loss(outputs, teacher_label.squeeze())
            else:
                loss_cls = criterion(outputs, targets)


        loss = loss_cls 
        loss_value = loss.item()

        if curr_iter % 100 == 0 and writer is not None:
            writer.add_scalar('loss/loss_cls', loss_cls.item(), curr_iter)
            writer.add_scalar('loss/loss', loss_value, curr_iter)

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        if epoch < args.router_warmup_epochs:
            optimizers[0].zero_grad()

        else:
            for optimizer in optimizers:
                optimizer.zero_grad()

        # this attribute is added by timm on one optimizer (adahessian)
        if amp:
            if epoch < args.router_warmup_epochs:
                params = []
                params += list(model.parameters())
                is_second_order = hasattr(optimizers[0], 'is_second_order') and optimizers[0].is_second_order

                loss_scaler(loss, optimizers[0], clip_grad=max_norm,
                        parameters=params, create_graph=is_second_order)

            else:
                params = []
                params += list(model.parameters())
                params += list(Router.parameters())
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

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return T, {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()

    if mode == 'super':
        config = sample_configs(choices=choices)
        model_module = unwrap_model(model)
        model_module.set_sample_config(config=config)
    else:
        config = retrain_config
        model_module = unwrap_model(model)
        model_module.set_sample_config(config=config)


    print("sampled model config: {}".format(config))
    parameters = model_module.get_sampled_params_numel(config)
    print("sampled model parameters: {}".format(parameters))

    for images, target in metric_logger.log_every(data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        # compute output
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
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate_lora(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1, epoch = 0, args = None):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()
    Router.eval()
    if mode == 'super':
        config = sample_configs(choices=choices)
        model_module = unwrap_model(model)
        # print(config)
        model_module.set_sample_config(config=config)
        
        block_specs = preprocess_config(config, choices, device)
        group_info = assign_groups(block_specs, 4)

        if epoch < args.router_warmup_epochs:
            expert_weights = Router(block_specs, T, group_info, warmup=True)
        else:
            expert_weights = Router(block_specs, T, group_info, warmup=False)

        for exp in expert_weights:
            exp.to(device, non_blocking=True)

        model_module.set_expert_weights(expert_weights)
    else:
        config = retrain_config
        model_module = unwrap_model(model)
        model_module.set_sample_config(config=config)

        block_specs = preprocess_config(config, choices, device)
        group_info = assign_groups(block_specs, 4)
        if epoch < args.router_warmup_epochs:
            expert_weights = Router(block_specs, T, group_info, warmup=True)
        else:
            expert_weights = Router(block_specs, T, group_info, warmup=False)
        for exp in expert_weights:
            exp.to(device, non_blocking=True)
        model_module.set_expert_weights(expert_weights)


    print("sampled model config: {}".format(config))
    parameters = model_module.get_sampled_params_numel(config)
    print("sampled model parameters: {}".format(parameters))

    for images, target in metric_logger.log_every(data_loader, 10, header):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        # compute output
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
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def decode_cand_tuple(cand_tuple):
    depth = cand_tuple[0]
    return depth, list(cand_tuple[1:depth+1]), list(cand_tuple[depth + 1: 2 * depth + 1]), cand_tuple[-1]


@torch.no_grad()
def evaluate_lora_6archs(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1, writer = None, args = None, epoch = 0):
    cands = []
    cands.append((12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 192)) 
    cands.append((12, 4, 4, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 192))
    # cands.append((13, 3.5, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 216))
    # cands.append((13, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 216))
    # cands.append((13, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 240))
    # cands.append((13, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 4, 4, 240))

    subnet_accuracies = []
    for i, cand in enumerate(cands):
        depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
        sampled_config = {}
        sampled_config['layer_num'] = depth
        sampled_config['mlp_ratio'] = mlp_ratio
        sampled_config['num_heads'] = num_heads
        sampled_config['embed_dim'] = [embed_dim]*depth

        test_stats = evaluate_lora(data_loader, model, device, amp=args.amp, choices=choices, mode = 'retrain', retrain_config=sampled_config, Router = Router, T = T, epoch = epoch, args = args)

        if writer is not None:
            writer.add_scalar('subnet_accs/S{}'.format(i), test_stats['acc1'], epoch)
            print('subnet {}: {}%'.format(i, test_stats['acc1']))

@torch.no_grad()
def observe_lora_outputs(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1, epoch = 0, writer = None, cand = None):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
    sampled_config = {}
    sampled_config['layer_num'] = depth
    sampled_config['mlp_ratio'] = mlp_ratio
    sampled_config['num_heads'] = num_heads
    sampled_config['embed_dim'] = [embed_dim]*depth
    model.eval()
    Router.eval()

    config = sampled_config
    model_module = unwrap_model(model)
    model_module.set_sample_config(config=config)

    expert_weights = Router(preprocess_config(config, choices, device), T)
    for exp in expert_weights:
        exp.to(device, non_blocking=True)
    model_module.set_expert_weights(expert_weights)

    for m in model_module.modules():
        if hasattr(m, 'observe_lora_output'):
            m.observe_lora_output = True
        if hasattr(m, 'similarity'):
            m.similarity = None
        


    print("sampled model config: {}".format(config))
    parameters = model_module.get_sampled_params_numel(config)
    print("sampled model parameters: {}".format(parameters))

    images, target = next(iter(data_loader))

    images = images.to(device, non_blocking=True)
    target = target.to(device, non_blocking=True)
    # compute output
    if amp:
        with torch.cuda.amp.autocast():
            output1 = model(images)
            # loss = criterion(output, target)
    else:
        output1 = model(images)
        # loss = criterion(output, target)

    # print(output)
    # for named_modules
    # lora_outputs = {}
    # for name, module in model.named_modules():
    #     if hasattr(module, 'lora_outputs'):
    #         lora_outputs[name] = module.lora_outputs
    
    # # save lora_outputs
    # torch.save(lora_outputs, 'lora_outputs_15.pt')

    if writer is not None:
        for name, module in model.named_modules():
            if hasattr(module, 'similarity'):
                if module.similarity is not None:
                    fig = plt.figure(figsize=(10,10))
                    sns.heatmap(module.similarity, annot=True, vmin=0, vmax=1)
                    plt.title(name)
                    writer.add_figure(f"{name}/similarity", fig, epoch)
                    
            if hasattr(module, 'original_lora_ratio'):
                if module.original_lora_ratio is not None:
                    writer.add_scalar(f"{name}/lora_ratio", module.original_lora_ratio.item(), epoch)

            
    for m in model_module.modules():
        if hasattr(m, 'observe_lora_output'):
            m.observe_lora_output = False

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    
subnet_configs = {
    # "config1":  (12, 3.5, 4, 4, 4, 4, 4, 3.5, 3.5, 3.5, 4, 3.5, 3.5, 4, 4, 3, 4, 4, 3, 3, 3, 3, 3, 4, 3, 192),
    # "config2":  (12, 4, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 3.5, 4, 3.5, 4, 4, 3, 4, 3, 4, 3, 3, 3, 3, 4, 4, 3, 192),
    "config3":  (12, 4, 4, 3.5, 4, 3.5, 4, 4, 4, 4, 3.5, 4, 3.5, 3, 4, 4, 3, 3, 3, 4, 3, 3, 4, 4, 3, 216),
    "config4":  (12, 4, 4, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 3.5, 3.5, 4, 4, 4, 3, 4, 3, 4, 4, 3, 3, 4, 4, 216),
    "config5":  (12, 3.5, 3.5, 3.5, 4, 4, 3.5, 4, 4, 4, 4, 3.5, 3.5, 4, 4, 3, 3, 3, 4, 3, 4, 4, 3, 3, 3, 240),
    "config6":  (12, 4, 4, 4, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 3, 4, 4, 3, 4, 4, 4, 4, 3, 4, 4, 240),
    "config7":  (13, 3.5, 4, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 3.5, 3.5, 3.5, 4, 4, 3, 3, 4, 4, 3, 4, 3, 3, 3, 4, 3, 192),
    "config8":  (13, 4, 3.5, 3.5, 4, 3.5, 3.5, 4, 3.5, 4, 4, 3.5, 4, 4, 4, 4, 3, 4, 3, 3, 4, 3, 4, 4, 4, 4, 3, 192),
    "config9":  (13, 3.5, 3.5, 3.5, 4, 3.5, 3.5, 4, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 3, 4, 3, 3, 216),
    "config10": (13, 3.5, 4, 4, 4, 3.5, 4, 4, 3.5, 4, 4, 3.5, 4, 3.5, 3, 4, 3, 3, 3, 4, 3, 3, 4, 3, 4, 3, 3, 216),
    "config11": (13, 3.5, 3.5, 4, 4, 3.5, 3.5, 4, 4, 3.5, 4, 3.5, 3.5, 3.5, 3, 3, 3, 4, 3, 3, 3, 3, 4, 4, 3, 3, 4, 240),
    "config12": (13, 3.5, 3.5, 3.5, 4, 3.5, 3.5, 3.5, 4, 3.5, 4, 3.5, 4, 4, 4, 3, 3, 3, 4, 3, 4, 4, 4, 3, 3, 3, 3, 240),
    "config13": (14, 3.5, 4, 4, 4, 4, 3.5, 4, 4, 4, 4, 4, 3.5, 3.5, 4, 4, 4, 3, 4, 4, 4, 4, 3, 4, 4, 3, 4, 3, 3, 192),
    "config14": (14, 4, 4, 4, 3.5, 4, 4, 3.5, 4, 3.5, 4, 3.5, 3.5, 4, 4, 3, 3, 4, 3, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 192),
    "config15": (14, 4, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 3.5, 4, 4, 3.5, 4, 4, 3, 4, 4, 3, 3, 3, 3, 3, 4, 3, 3, 4, 4, 4, 216),
    "config16": (14, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3.5, 3.5, 4, 3, 4, 3, 4, 4, 3, 4, 3, 4, 4, 3, 4, 3, 216),
    "config17": (14, 4, 4, 4, 3.5, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 3.5, 4, 3, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 4, 3, 240),
    "config18": (14, 3.5, 3.5, 4, 4, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 3, 3, 4, 3, 3, 4, 4, 4, 4, 4, 4, 3, 3, 4, 240),
}

checkpoint_paths = {
    # "config1": "/home/data_jm/subnets_from_scratch/config1_18/config1/checkpoint.pth",
    # "config2": "/home/data_jm/subnets_from_scratch/config1_18/config2/checkpoint.pth",
    "config3": "/home/data_jm/subnets_from_scratch/config1_18/config3/checkpoint.pth",
    "config4": "/home/data_jm/subnets_from_scratch/config1_18/config4/checkpoint.pth",
    "config5": "/home/data_jm/subnets_from_scratch/config1_18/config5/checkpoint.pth",
    "config6": "/home/data_jm/subnets_from_scratch/config1_18/config6/checkpoint.pth",
    "config7": "/home/data_jm/subnets_from_scratch/config1_18/config7/checkpoint.pth",
    "config8": "/home/data_jm/subnets_from_scratch/config1_18/config8/checkpoint.pth",
    "config9": "/home/data_jm/subnets_from_scratch/config1_18/config9/checkpoint.pth",
    "config10": "/home/data_jm/subnets_from_scratch/config1_18/config10/checkpoint.pth",
    "config11": "/home/data_jm/subnets_from_scratch/config1_18/config11/checkpoint.pth",
    "config12": "/home/data_jm/subnets_from_scratch/config1_18/config12/checkpoint.pth",
    "config13": "/home/data_jm/subnets_from_scratch/config1_18/config13/checkpoint.pth",
    "config14": "/home/data_jm/subnets_from_scratch/config1_18/config14/checkpoint.pth",
    "config15": "/home/data_jm/subnets_from_scratch/config1_18/config15/checkpoint.pth",
    "config16": "/home/data_jm/subnets_from_scratch/config1_18/config16/checkpoint.pth",
    "config17": "/home/data_jm/subnets_from_scratch/config1_18/config17/checkpoint.pth",
    "config18": "/home/data_jm/subnets_from_scratch/config1_18/config18/checkpoint.pth",
}

def observe_featmap_rank(images, model, Router, choices, device):
    # cands = []
    # cands.append((12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 240))
    # cands.append((12, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 240))
    # cands.append((13, 3.5, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 240))
    # cands.append((13, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 240))
    # cands.append((14, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 4, 240))
    # cands.append((14, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 4, 4, 3, 4, 240))

    configs = []
    # append configs that have 240 dim
    # configs.append('config5')
    # configs.append('config6')
    # configs.append('config11')
    # configs.append('config12')
    # configs.append('config17')
    # configs.append('config18')

    # append all configs
    for config in subnet_configs.keys():
        configs.append(config)

    feature_maps = []
    def hook_fn(module, input, output):
        feature_maps.append(output.mean(dim=-1))

    hook = model.norm.register_forward_hook(hook_fn)

    # model.eval()
    # Router.eval()
    for i, config in enumerate(configs):
        cand = subnet_configs[config]
        depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
        sampled_config = {}
        sampled_config['layer_num'] = depth
        sampled_config['mlp_ratio'] = mlp_ratio
        sampled_config['num_heads'] = num_heads
        sampled_config['embed_dim'] = [embed_dim]*depth

        model_module = unwrap_model(model)
        model_module.set_sample_config(config=sampled_config)

@torch.no_grad()
def observe_lora_sim(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1, epoch = 0, args = None):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    for m in model.modules():
        if hasattr(m, 'observe_lora_output'):
            print(m.observe_lora_output)
            m.observe_lora_output = True
            print(m.observe_lora_output)


    # switch to evaluation mode
    model.eval()
    Router.eval()
    if mode == 'super':
        config = sample_configs(choices=choices)
        model_module = unwrap_model(model)
        # print(config)
        model_module.set_sample_config(config=config)
        
        block_specs = preprocess_config(config, choices, device)
        group_info = assign_groups(block_specs, 4)

        if epoch < args.router_warmup_epochs:
            expert_weights = Router(block_specs, T, group_info, warmup=True)
        else:
            expert_weights = Router(block_specs, T, group_info, warmup=False)

        for exp in expert_weights:
            exp.to(device, non_blocking=True)

        model_module.set_expert_weights(expert_weights)
    else:
        config = retrain_config
        model_module = unwrap_model(model)
        model_module.set_sample_config(config=config)

        block_specs = preprocess_config(config, choices, device)
        group_info = assign_groups(block_specs, 4)
        if epoch < args.router_warmup_epochs:
            expert_weights = Router(block_specs, T, group_info, warmup=True)
        else:
            expert_weights = Router(block_specs, T, group_info, warmup=False)
        for exp in expert_weights:
            exp.to(device, non_blocking=True)
        model_module.set_expert_weights(expert_weights)


    images, target = next(iter(data_loader))
    
    images = images.to(device, non_blocking=True)
    target = target.to(device, non_blocking=True)
    # compute output
    if amp:
        with torch.cuda.amp.autocast():
            output = model(images)
            loss = criterion(output, target)
    else:
        output = model(images)
        loss = criterion(output, target)

@torch.no_grad()
def merge_weights(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1, epoch = 0, args = None):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()
    Router.eval()
    if mode == 'super':
        config = sample_configs(choices=choices)
        model_module = unwrap_model(model)
        # print(config)
        model_module.set_sample_config(config=config)
        
        block_specs = preprocess_config(config, choices, device)
        group_info = assign_groups(block_specs, 4)

        if epoch < args.router_warmup_epochs:
            expert_weights = Router(block_specs, T, group_info, warmup=True)
        else:
            expert_weights = Router(block_specs, T, group_info, warmup=False)

        for exp in expert_weights:
            exp.to(device, non_blocking=True)

        model_module.set_expert_weights(expert_weights)
    else:
        config = retrain_config
        model_module = unwrap_model(model)
        model_module.set_sample_config(config=config)

        block_specs = preprocess_config(config, choices, device)
        group_info = assign_groups(block_specs, 4)
        if epoch < args.router_warmup_epochs:
            expert_weights = Router(block_specs, T, group_info, warmup=True)
        else:
            expert_weights = Router(block_specs, T, group_info, warmup=False)
        for exp in expert_weights:
            exp.to(device, non_blocking=True)
        model_module.set_expert_weights(expert_weights)

    for m in model_module.modules():
        if hasattr(m, 'merge_weights'):
            m.merge_weights()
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

# def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                     data_loader: Iterable, optimizers,
#                     device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
#                     model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,
#                     amp: bool = True, teacher_model: torch.nn.Module = None,
#                     teach_loss: torch.nn.Module = None, choices=None, mode='super', retrain_config=None):
#     model.train()
#     criterion.train()

#     # set random seed
#     random.seed(epoch)

#     metric_logger = utils.MetricLogger(delimiter="  ")
#     metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
#     header = 'Epoch: [{}]'.format(epoch)
#     print_freq = 10
#     if mode == 'retrain':
#         config = retrain_config
#         model_module = unwrap_model(model)
#         print(config)
#         model_module.set_sample_config(config=config)
#         print(model_module.get_sampled_params_numel(config))

#     for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
#         samples = samples.to(device, non_blocking=True)
#         targets = targets.to(device, non_blocking=True)

#         # sample random config
#         if mode == 'super':
#             # print(choices)
#             config = sample_configs(choices=choices)
#             model_module = unwrap_model(model)
#             # print(config)
#             model_module.set_sample_config(config=config)
#         elif mode == 'retrain':
#             config = retrain_config
#             model_module = unwrap_model(model)
#             model_module.set_sample_config(config=config)
#         if mixup_fn is not None:
#             samples, targets = mixup_fn(samples, targets)
#         if amp:
#             with torch.cuda.amp.autocast():
#                 if teacher_model:
#                     with torch.no_grad():
#                         teach_output = teacher_model(samples)
#                     _, teacher_label = teach_output.topk(1, 1, True, True)
#                     outputs = model(samples)
#                     loss = 1/2 * criterion(outputs, targets) + 1/2 * teach_loss(outputs, teacher_label.squeeze())
#                 else:
#                     outputs = model(samples)
#                     loss = criterion(outputs, targets)
#         else:
#             outputs = model(samples)
#             if teacher_model:
#                 with torch.no_grad():
#                     teach_output = teacher_model(samples)
#                 _, teacher_label = teach_output.topk(1, 1, True, True)
#                 loss = 1 / 2 * criterion(outputs, targets) + 1 / 2 * teach_loss(outputs, teacher_label.squeeze())
#             else:
#                 loss = criterion(outputs, targets)

#         loss_value = loss.item()

#         if not math.isfinite(loss_value):
#             print("Loss is {}, stopping training".format(loss_value))
#             sys.exit(1)

#         optimizer.zero_grad()

#         # this attribute is added by timm on one optimizer (adahessian)
#         if amp:
#             is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
#             loss_scaler(loss, optimizer, clip_grad=max_norm,
#                     parameters=model.parameters(), create_graph=is_second_order)
#         else:
#             loss.backward()
#             optimizer.step()

#         torch.cuda.synchronize()
#         if model_ema is not None:
#             model_ema.update(model)

#         metric_logger.update(loss=loss_value)
#         metric_logger.update(lr=optimizer.param_groups[0]["lr"])

#     # gather the stats from all processes
#     metric_logger.synchronize_between_processes()
#     print("Averaged stats:", metric_logger)
#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def train_one_epoch_lora(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizers,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,
                    amp: bool = True, teacher_model: torch.nn.Module = None,
                    teach_loss: torch.nn.Module = None, choices=None, mode='super', retrain_config=None, Router = None, writer = None, args = None):
    
    model.train()
    criterion.train()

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
            
            expert_weights = Router(preprocess_config(config, choices, device), T)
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
        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)
        if amp:
            with torch.cuda.amp.autocast():
                if teacher_model:
                    with torch.no_grad():
                        teach_output = teacher_model(samples)
                    _, teacher_label = teach_output.topk(1, 1, True, True)
                    outputs = model(samples)
                    loss = 1/2 * criterion(outputs, targets) + 1/2 * teach_loss(outputs, teacher_label.squeeze())
                else:
                    outputs = model(samples)
                    loss = criterion(outputs, targets)
        else:
            outputs = model(samples)
            if teacher_model:
                with torch.no_grad():
                    teach_output = teacher_model(samples)
                _, teacher_label = teach_output.topk(1, 1, True, True)
                loss = 1 / 2 * criterion(outputs, targets) + 1 / 2 * teach_loss(outputs, teacher_label.squeeze())
            else:
                loss = criterion(outputs, targets)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        for optimizer in optimizers:
            optimizer.zero_grad()

        # this attribute is added by timm on one optimizer (adahessian)
        if amp:
            params = []
            params += list(model.parameters())
            params += list(Router.parameters())
            is_second_order = hasattr(optimizers[0], 'is_second_order') and optimizers[0].is_second_order

            loss_scaler(loss, optimizers, clip_grad=max_norm,
                    parameters=params, create_graph=is_second_order)
        else:
            loss.backward()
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
def evaluate_lora(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()
    if mode == 'super':
        config = sample_configs(choices=choices)
        model_module = unwrap_model(model)
        # print(config)
        model_module.set_sample_config(config=config)
        
        expert_weights = Router(preprocess_config(config, choices, device), T)
        for exp in expert_weights:
            exp.to(device, non_blocking=True)

        model_module.set_expert_weights(expert_weights)
    else:
        config = retrain_config
        model_module = unwrap_model(model)
        model_module.set_sample_config(config=config)

        expert_weights = Router(preprocess_config(config, choices, device), T)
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
    cands.append((13, 3.5, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 216))
    cands.append((13, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 216))
    cands.append((13, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 240))
    cands.append((13, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 4, 4, 240))

    subnet_accuracies = []
    for i, cand in enumerate(cands):
        depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
        sampled_config = {}
        sampled_config['layer_num'] = depth
        sampled_config['mlp_ratio'] = mlp_ratio
        sampled_config['num_heads'] = num_heads
        sampled_config['embed_dim'] = [embed_dim]*depth

        test_stats = evaluate_lora(data_loader, model, device, amp=args.amp, choices=choices, mode = 'retrain', retrain_config=sampled_config, Router = Router, T = T)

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
    

@torch.no_grad()
def observe_lora_sim(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1):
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
    if mode == 'super':
        config = sample_configs(choices=choices)
        model_module = unwrap_model(model)
        # print(config)
        model_module.set_sample_config(config=config)
        
        expert_weights = Router(preprocess_config(config, choices, device), T)
        for exp in expert_weights:
            exp.to(device, non_blocking=True)

        model_module.set_expert_weights(expert_weights)
    else:
        config = retrain_config
        model_module = unwrap_model(model)
        model_module.set_sample_config(config=config)

        expert_weights = Router(preprocess_config(config, choices, device), T)
        for exp in expert_weights:
            exp.to(device, non_blocking=True)
        model_module.set_expert_weights(expert_weights)


    print("sampled model config: {}".format(config))
    parameters = model_module.get_sampled_params_numel(config)
    print("sampled model parameters: {}".format(parameters))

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
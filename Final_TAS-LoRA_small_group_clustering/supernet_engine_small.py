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

def assign_groups(block_specs, num_modules, target_num_groups=12):
    block_specs = block_specs.squeeze(0)
    num_blocks = block_specs.shape[0]
    
    # 1. N에 따른 각 속성별 가용 레벨(Resolution) 결정
    # 기본은 모두 3레벨 (0, 1, 2)
    r_e, r_h, r_m = 3, 3, 3 

    if target_num_groups <= 18:
        r_m = 2 # MLP (0,1) 병합 시작
    if target_num_groups <= 12:
        r_h = 2 # Head (0,1) 병합 시작
    if target_num_groups <= 8:
        r_e = 2 # Embed (0,1) 병합 시작
    
    # 특별 케이스: N=9인 경우 (MLP를 아예 하나로 통합)
    if target_num_groups == 9:
        r_e, r_h, r_m = 3, 3, 1

    def reduce_idx(idx, resolution):
        if resolution == 3: return idx               # 0, 1, 2 유지
        if resolution == 2: return 1 if idx >= 2 else 0 # (0,1) -> 0, (2) -> 1
        if resolution == 1: return 0               # 모두 병합
        return 0

    group_ids = torch.zeros(num_blocks, dtype=torch.long)
    for i in range(num_blocks):
        m_idx = reduce_idx(block_specs[i, 0].item(), r_m)
        h_idx = reduce_idx(block_specs[i, 1].item(), r_h)
        e_idx = reduce_idx(block_specs[i, 2].item(), r_e)

        # 2. 결정된 레벨에 맞춰 새로운 Group ID 생성
        # 공식: (Embed * (H_res * M_res)) + (Head * M_res) + MLP
        group_id = (e_idx * (r_h * r_m)) + (h_idx * r_m) + m_idx
        group_ids[i] = group_id 

    return group_ids.unsqueeze(1).expand(num_blocks, num_modules)

# def assign_groups(block_specs, num_modules, target_num_groups):
#     block_specs = block_specs.squeeze(0)
#     num_blocks = block_specs.shape[0]
#     group_ids = torch.zeros(num_blocks, dtype=torch.long)
#     for i in range(num_blocks):
#         mlp_ratio_idx = block_specs[i, 0].item()
#         num_heads_idx = block_specs[i, 1].item()
#         embed_dim_idx = block_specs[i, 2].item()

#         assert mlp_ratio_idx in (0,1,2), f"mlp_ratio_idx must be 0 or 1, got {mlp_ratio_idx}"
#         assert num_heads_idx  in (0,1,2), f"num_heads_idx  must be 0 or 1, got {num_heads_idx}"
#         assert embed_dim_idx  in (0,1,2), f"embed_dim_idx must be 0/1/2, got {embed_dim_idx}"

#         # group_id = mlp_ratio_idx*6 + num_heads_idx*3 + embed_dim_idx
#         group_id = mlp_ratio_idx*9 + num_heads_idx*3 + embed_dim_idx
#         group_ids[i] = group_id

#     # (num_blocks,) => (num_blocks, num_modules)
#     group_info = group_ids.unsqueeze(1).expand(num_blocks, num_modules)
#     return group_info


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
            group_info = assign_groups(block_specs, 4, target_num_groups = args.target_num_groups)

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
        group_info = assign_groups(block_specs, 4, target_num_groups = args.target_num_groups)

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
        group_info = assign_groups(block_specs, 4 , target_num_groups = args.target_num_groups)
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
def evaluate_lora_small_archs(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1, writer = None, args = None, epoch = 0):
    cands = []
    cands.append((13, 3.0, 4.0, 3.0, 3.5, 3.5, 3.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 6, 5, 7, 5, 5, 5, 6, 7, 7, 7, 7, 6, 5, 384)) 
    cands.append((13, 3.0, 3.5, 3.5, 3.5, 3.0, 3.5, 4.0, 3.5, 4.0, 4.0, 4.0, 4.0, 4.0, 7, 5, 7, 5, 6, 5, 6, 6, 6, 7, 7, 7, 7, 384))
    cands.append((
    13,  # DEPTH
    3.0, 3.5, 3.0, 3.5, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 3.5, 4.0,  # MLP_RATIO
    6, 6, 5, 7, 5, 5, 5, 6, 6, 7, 7, 6, 7,  # NUM_HEADS
    384  # EMBED_DIM
    )
    )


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
        group_info = assign_groups(block_specs, 4, target_num_groups = args.target_num_groups)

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
        group_info = assign_groups(block_specs, 4, target_num_groups = args.target_num_groups)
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
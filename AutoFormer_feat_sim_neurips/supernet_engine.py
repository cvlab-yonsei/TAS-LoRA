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


def preprocess_config(config, choices, device):
    # 평균과 표준편차 계산
    means = {key: np.mean(value) for key, value in choices.items()}
    stds = {key: np.std(value) for key, value in choices.items()}

    # config 값을 normalize하고 길이 14로 패딩
    normalized_config = {}
    for key, value in config.items():
        if key in means:
            normalized_values = [(x - means[key]) / stds[key] for x in value]
            # 길이가 14보다 짧으면 0으로 패딩
            if len(normalized_values) < 14:
                normalized_values += [0] * (14 - len(normalized_values))
            normalized_config[key] = normalized_values
        else:
            normalized_config[key] = value

    # torch.tensor로 변환하고 cuda로 올리기
    tensor_config = {key: torch.tensor(value, dtype=torch.float32).to(device, non_blocking=True) for key, value in normalized_config.items()}

    return tensor_config

def sample_configs(choices):

    config = {}
    dimensions = ['mlp_ratio', 'num_heads']
    depth = random.choice(choices['depth'])
    for dimension in dimensions:
        config[dimension] = [random.choice(choices[dimension]) for _ in range(depth)]

    config['embed_dim'] = [random.choice(choices['embed_dim'])]*depth

    config['layer_num'] = depth
    return config

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,
                    amp: bool = True, teacher_model: torch.nn.Module = None,
                    teach_loss: torch.nn.Module = None, choices=None, mode='super', retrain_config=None):
    model.train()
    criterion.train()

    # set random seed
    random.seed(epoch)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10
    if mode == 'retrain':
        config = retrain_config
        model_module = unwrap_model(model)
        print(config)
        model_module.set_sample_config(config=config)
        print(model_module.get_sampled_params_numel(config))

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # sample random config
        if mode == 'super':
            # print(choices)
            config = sample_configs(choices=choices)
            model_module = unwrap_model(model)
            # print(config)
            model_module.set_sample_config(config=config)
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

        optimizer.zero_grad()

        # this attribute is added by timm on one optimizer (adahessian)
        if amp:
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=is_second_order)
        else:
            loss.backward()
            optimizer.step()

        torch.cuda.synchronize()
        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def train_one_epoch_lora(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None,
                    amp: bool = True, teacher_model: torch.nn.Module = None,
                    teach_loss: torch.nn.Module = None, choices=None, mode='super', retrain_config=None, Router = None):
    model.train()
    criterion.train()

    # set random seed
    random.seed(epoch)

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10
    if mode == 'retrain':
        config = retrain_config
        model_module = unwrap_model(model)
        print(config)
        model_module.set_sample_config(config=config)
        print(model_module.get_sampled_params_numel(config))

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # sample random config
        if mode == 'super':
            # print(choices)
            config = sample_configs(choices=choices)
            model_module = unwrap_model(model)
            # print(config)
            model_module.set_sample_config(config=config)
            
            expert_weights = Router(preprocess_config(config, choices, device))
            model_module.set_expert_weights(expert_weights.to(device, non_blocking=True))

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

        optimizer.zero_grad()

        # this attribute is added by timm on one optimizer (adahessian)
        if amp:
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=is_second_order)
        else:
            loss.backward()
            optimizer.step()

        torch.cuda.synchronize()
        if model_ema is not None:
            model_ema.update(model)

        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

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

def decode_cand_tuple(cand_tuple):
    depth = cand_tuple[0]
    return depth, list(cand_tuple[1:depth+1]), list(cand_tuple[depth + 1: 2 * depth + 1]), cand_tuple[-1]

@torch.no_grad()
def evaluate_6archs(data_loader, model, device, amp=True, choices=None, mode='super', retrain_config=None, Router=None, T = 1, writer = None, args = None, epoch = 0):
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

        test_stats = evaluate(data_loader, model, device, amp=args.amp, choices=choices, mode = 'retrain', retrain_config=sampled_config)

        if writer is not None:
            writer.add_scalar('subnet_accs/S{}'.format(i), test_stats['acc1'], epoch)
            print('subnet {}: {}%'.format(i, test_stats['acc1']))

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


def observe_featmap_sim(images, model, device):
    # cands = []
    # cands.append((12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 240))
    # cands.append((12, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 240))
    # cands.append((13, 3.5, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 240))
    # cands.append((13, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 240))
    # cands.append((14, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 4, 240))
    # cands.append((14, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 4, 4, 3, 4, 240))

    configs = []
    # append configs that have 240 dim
    configs.append('config5')
    configs.append('config6')
    configs.append('config11')
    configs.append('config12')
    configs.append('config17')
    configs.append('config18')

    feature_maps = []
    def hook_fn(module, input, output):
        feature_maps.append(output.mean(dim=-1))

    hook = model.norm.register_forward_hook(hook_fn)

    model.eval()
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

        images = images.to(device, non_blocking=True)
        output = model_module(images)

    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics.pairwise import cosine_similarity

    # 1. Feature map 리스트를 Tensor로 변환 (각 feature map을 Flatten)
    flattened_features = [f[:,:].view(f.shape[0], -1).cpu().detach() for f in feature_maps]  # (N, D) -> (D,)
    for f in feature_maps:
        print(f.shape)

    # 2. Similarity Matrix 계산 (코사인 유사도)
    sim_matrix = np.zeros((len(flattened_features), len(flattened_features)))

    for i in range(len(flattened_features)):
        for j in range(len(flattened_features)):
            sim_matrix[i, j] = torch.nn.functional.cosine_similarity(
                flattened_features[i], 
                flattened_features[j], dim = 1
            ).mean()

    print(torch.tensor(sim_matrix))
    # 3. 히트맵 그리기
    plt.figure(figsize=(6, 5))
    sns.heatmap(sim_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Map Similarity (Cosine)")
    plt.xlabel("Candidate Index")
    plt.ylabel("Candidate Index")
    plt.savefig("feature_map_similarity.pdf")
    # plt.



def observe_featmap_rank(images, model, device):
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

    model.eval()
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

        images = images.to(device, non_blocking=True)
        output = model_module(images)

    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics.pairwise import cosine_similarity

    B, N = feature_maps[0].shape
    padded_feature_maps = []
    for f in feature_maps:
        if f.shape[-1] < 240:
            f = F.pad(f, (0, 240 - f.shape[-1]), mode='constant', value=0)
        f= f.unsqueeze(0)
        print(f.shape)
        padded_feature_maps.append(f)

    # Concat feature maps along the batch dimension
    all_features = torch.cat(padded_feature_maps, dim=0)  # (num_configs, B, N, D)
    all_features = all_features.view(all_features.shape[0], -1)  # Flatten to (B * num_configs, D)
    print(all_features.shape)

    # Calculate effective rank
    print(effective_rank(all_features))

    # B, N, _ = feature_maps[0].shape
    # padded_feature_maps = []
    # for f in feature_maps:
    #     if f.shape[-1] < 240:
    #         f = F.pad(f, (0, 240 - f.shape[-1]), mode='constant', value=0)

    #     print(f.shape)
    #     padded_feature_maps.append(f)

    # # Concat feature maps along the batch dimension
    # all_features = torch.cat(padded_feature_maps, dim=0)  # (B * num_configs, N, D)
    # all_features = all_features.view(-1, N * 240)  # Flatten to (B * num_configs, D)

    # print(all_features.shape)

    # # Calculate effective rank
    # print(effective_rank(all_features))


def observe_featmap_sim_from_scratch(images, model, device):
    import torch
    # cands = []
    # cands.append((12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 240))
    # cands.append((12, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 240))
    # cands.append((13, 3.5, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 240))
    # cands.append((13, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 240))
    # cands.append((14, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 4, 240))
    # cands.append((14, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 4, 4, 3, 4, 240))

    configs = []
    # append configs that have 240 dim
    configs.append("config5")
    configs.append("config6")
    configs.append("config11")
    configs.append("config12")
    configs.append("config17")
    configs.append("config18")

    # configs.append('')


    feature_maps = []
    def hook_fn(module, input, output):
        feature_maps.append(output.mean(dim=-1))

    hook = model.norm.register_forward_hook(hook_fn)

    model.eval()
    for i, config in enumerate(configs):
        cand = subnet_configs[config]
        checkpoint_path = checkpoint_paths[config]
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)
        depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
        sampled_config = {}
        sampled_config['layer_num'] = depth
        sampled_config['mlp_ratio'] = mlp_ratio
        sampled_config['num_heads'] = num_heads
        sampled_config['embed_dim'] = [embed_dim]*depth

        model_module = unwrap_model(model)
        model_module.set_sample_config(config=sampled_config)

        images = images.to(device, non_blocking=True)
        output = model_module(images)

    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics.pairwise import cosine_similarity

    # 1. Feature map 리스트를 Tensor로 변환 (각 feature map을 Flatten)
    flattened_features = [f[:,:].view(f.shape[0], -1).cpu().detach() for f in feature_maps]  # (N, D) -> (D,)
    for f in feature_maps:
        print(f.shape)

    # 2. Similarity Matrix 계산 (코사인 유사도)
    sim_matrix = np.zeros((len(flattened_features), len(flattened_features)))

    for i in range(len(flattened_features)):
        for j in range(len(flattened_features)):
            sim_matrix[i, j] = torch.nn.functional.cosine_similarity(
                flattened_features[i], 
                flattened_features[j], dim = 1
            ).mean()

    print(torch.tensor(sim_matrix))
    # 3. 히트맵 그리기
    plt.figure(figsize=(6, 5))
    sns.heatmap(sim_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Map Similarity (Cosine)")
    plt.xlabel("Candidate Index")
    plt.ylabel("Candidate Index")
    plt.savefig("feature_map_similarity.pdf")

def effective_rank(X):
    # X: (n_samples, n_features) or (n_features, n_samples)
    # sigma = torch.linalg.svdvals(X)
    svd_out = torch.svd(X, some=False, compute_uv=False)
    # torch.svd returns namedtuple (U,S,V), but when compute_uv=False,
    # U,V are empty tensors and S contains sorted singular values.
    sigma = svd_out.S
    p = sigma / sigma.sum()
    # 안전 로그
    p = p + 1e-12
    return torch.exp(-(p * p.log()).sum()).item()

def observe_featmap_rank_from_scratch(images, model, device):
    import torch
    # cands = []
    # cands.append((12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 240))
    # cands.append((12, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 240))
    # cands.append((13, 3.5, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 240))
    # cands.append((13, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 240))
    # cands.append((14, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 4, 240))
    # cands.append((14, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 4, 4, 3, 4, 240))

    configs = []
    # append configs that have 240 dim
    # configs.append("config5")
    # configs.append("config6")
    # configs.append("config11")
    # configs.append("config12")
    # configs.append("config17")
    # configs.append("config18")
    for config in subnet_configs.keys():
        configs.append(config)

    # configs.append('')


    feature_maps = []
    def hook_fn(module, input, output):
        feature_maps.append(output.mean(dim=-1))

    hook = model.norm.register_forward_hook(hook_fn)

    model.eval()
    for i, config in enumerate(configs):
        cand = subnet_configs[config]
        checkpoint_path = checkpoint_paths[config]
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)
        depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
        sampled_config = {}
        sampled_config['layer_num'] = depth
        sampled_config['mlp_ratio'] = mlp_ratio
        sampled_config['num_heads'] = num_heads
        sampled_config['embed_dim'] = [embed_dim]*depth

        model_module = unwrap_model(model)
        model_module.set_sample_config(config=sampled_config)

        images = images.to(device, non_blocking=True)
        output = model_module(images)

    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics.pairwise import cosine_similarity

    B, N = feature_maps[0].shape
    padded_feature_maps = []
    for f in feature_maps:
        if f.shape[-1] < 240:
            f = F.pad(f, (0, 240 - f.shape[-1]), mode='constant', value=0)
        f= f.unsqueeze(0)
        print(f.shape)
        padded_feature_maps.append(f)

    # Concat feature maps along the batch dimension
    all_features = torch.cat(padded_feature_maps, dim=0)  # (num_configs, B, N, D)
    all_features = all_features.view(all_features.shape[0], -1)  # Flatten to (B * num_configs, D)
    print(all_features.shape)

    # Calculate effective rank
    print(effective_rank(all_features))

    # B, N, _ = feature_maps[0].shape
    # padded_feature_maps = []
    # for f in feature_maps:
    #     if f.shape[-1] < 240:
    #         f = F.pad(f, (0, 240 - f.shape[-1]), mode='constant', value=0)

    #     padded_feature_maps.append(f)

    # # Concat feature maps along the batch dimension
    # all_features = torch.cat(padded_feature_maps, dim=0)  # (B * num_configs, N, D)
    # all_features = all_features.view(-1, N * 240)  # Flatten to (B * num_configs, D)

    # # Calculate effective rank
    # print(effective_rank(all_features))

    
    

from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18

__all__ = ["svcca_distance", "pwcca_distance", "CCAHook"]

_device = "cuda" if torch.cuda.is_available() else "cpu"


def svd_reduction(tensor: torch.Tensor, accept_rate=0.99):
    left, diag, right = torch.svd(tensor)
    full = diag.abs().sum()
    ratio = diag.abs().cumsum(dim=0) / full
    num = torch.where(ratio < accept_rate,
                      torch.ones(1).to(ratio.device),
                      torch.zeros(1).to(ratio.device)
                      ).sum()
    return tensor @ right[:, :int(num)]


def zero_mean(tensor: torch.Tensor, dim):
    return tensor - tensor.mean(dim=dim, keepdim=True)


def _svd_cca(x, y):
    u_1, s_1, v_1 = x.svd()
    u_2, s_2, v_2 = y.svd()
    uu = u_1.t() @ u_2
    try:
        u, diag, v = (uu).svd()
    except RuntimeError as e:
        raise e
    a = v_1 @ s_1.reciprocal().diag() @ u
    b = v_2 @ s_2.reciprocal().diag() @ v
    return a, b, diag


def _cca(x, y, method):
    """
    Canonical Correlation Analysis,
    cf. Press 2011 "Cannonical Correlation Clarified by Singular Value Decomposition"
    :param x: data matrix [data, neurons]
    :param y: data matrix [data, neurons]
    :param method: computational method "svd"  or "qr"
    :return: _cca vectors for input x, _cca vectors for input y, canonical correlations
    """
    assert x.size(0) == y.size(0), f"Number of data needs to be same but {x.size(0)} and {y.size(0)}"
    assert x.size(0) >= x.size(1) and y.size(0) >= y.size(1), f"data[0] should be larger than data[1]"
    assert method in ("svd", "qr"), "Unknown method"

    x = zero_mean(x, dim=0)
    y = zero_mean(y, dim=0)
    return _svd_cca(x, y)


def svcca_distance(x, y, method="svd"):
    """
    SVCCA distance proposed in Raghu et al. 2017
    :param x: data matrix [data, neurons]
    :param y: data matrix [data, neurons]
    :param method: computational method "svd" (default) or "qr"
    """
    x = svd_reduction(x)
    y = svd_reduction(y)
    div = min(x.size(1), y.size(1))
    a, b, diag = _cca(x, y, method=method)
    return 1 - diag.sum() / div


# def observe_featmap_sim(images, model, device):

#     def centered_kernel_alignment(K, L):
#         """Computes CKA similarity between two Gram matrices."""
#         def hsic(K, L):
#             return np.trace(K @ L) / (np.linalg.norm(K, 'fro') * np.linalg.norm(L, 'fro'))
        
#         return hsic(K, L)

#     def gram_linear(X):
#         """Computes the linear kernel Gram matrix."""
#         return X @ X.T

#     configs = []
#     # append configs that have 240 dim
#     configs.append("config5")
#     configs.append("config6")
#     configs.append("config11")
#     configs.append("config12")
#     configs.append("config17")
#     configs.append("config18")
# #     configs = [
# #     'config15',  # index 12
# #     'config5',   # index 2
# #     'config3',   # index 0
# #     'config16',  # index 13
# #     'config7',   # index 4
# #     'config9',   # index 6
# # ]


#     feature_maps = []
#     def hook_fn(module, input, output):
#         feature_maps.append(output[:, 1:, :])

#     hook = model.norm.register_forward_hook(hook_fn)

#     model.eval()
#     for i, config in enumerate(configs):
#         cand = subnet_configs[config]
#         depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
#         sampled_config = {}
#         sampled_config['layer_num'] = depth
#         sampled_config['mlp_ratio'] = mlp_ratio
#         sampled_config['num_heads'] = num_heads
#         sampled_config['embed_dim'] = [embed_dim]*depth

#         model_module = unwrap_model(model)
#         model_module.set_sample_config(config=sampled_config)

#         images = images.to(device, non_blocking=True)
#         output = model_module(images)

#     import torch
#     import numpy as np
#     import matplotlib.pyplot as plt
#     import seaborn as sns
#     from sklearn.metrics.pairwise import cosine_similarity

#     # 1. Feature map 리스트를 Tensor로 변환 (각 feature map을 Flatten)
#     flattened_features = [f[:,:].view(f.shape[0], -1).cpu().detach().numpy() for f in feature_maps]  # (N, D) -> (D,)

#     # 2. Similarity Matrix 계산 (코사인 유사도)
#     sim_matrix = np.zeros((len(flattened_features), len(flattened_features)))

#     for i in range(len(flattened_features)):
#         for j in range(len(flattened_features)):
#             X = flattened_features[i]
#             Y = flattened_features[j]
            
#             # Gram matrix (linear kernel)
#             K = gram_linear(X)
#             L = gram_linear(Y)
            
#             # Compute CKA
#             sim_matrix[i, j] = centered_kernel_alignment(K, L)
#     print(torch.tensor(sim_matrix))
#     # 3. 히트맵 그리기
#     plt.figure(figsize=(6, 5))
#     sns.heatmap(sim_matrix, annot=True, cmap="coolwarm", fmt=".2f")
#     plt.title("Feature Map Similarity (Cosine)")
#     plt.xlabel("Candidate Index")
#     plt.ylabel("Candidate Index")
#     plt.savefig("feature_map_similarity.pdf")




# def observe_featmap_sim_from_scratch(images, model, device):
#     import torch

#     def centered_kernel_alignment(K, L):
#         """Computes CKA similarity between two Gram matrices."""
#         def hsic(K, L):
#             return np.trace(K @ L) / (np.linalg.norm(K, 'fro') * np.linalg.norm(L, 'fro'))
        
#         return hsic(K, L)

#     def gram_linear(X):
#         """Computes the linear kernel Gram matrix."""
#         return X @ X.T

#     # configs = []
#     # # append configs that have 240 dim
#     # configs.append("config5")
#     # configs.append("config6")
#     # configs.append("config11")
#     # configs.append("config12")
#     # configs.append("config17")
#     # configs.append("config18")
#     configs = [
#     'config15',  # index 12
#     'config5',   # index 2
#     'config3',   # index 0
#     'config16',  # index 13
#     'config7',   # index 4
#     'config9',   # index 6
# ]

#     feature_maps = []
#     def hook_fn(module, input, output):
#         feature_maps.append(output[:, 1:, :])

#     hook = model.blocks[-1].register_forward_hook(hook_fn)

#     model.train()
#     for i, config in enumerate(configs):
#         cand = subnet_configs[config]
#         checkpoint_path = checkpoint_paths[config]
#         checkpoint = torch.load(checkpoint_path, map_location='cpu')
#         model.load_state_dict(checkpoint['model'], strict=False)
#         depth, mlp_ratio, num_heads, embed_dim = decode_cand_tuple(cand)
#         sampled_config = {}
#         sampled_config['layer_num'] = depth
#         sampled_config['mlp_ratio'] = mlp_ratio
#         sampled_config['num_heads'] = num_heads
#         sampled_config['embed_dim'] = [embed_dim]*depth

#         model_module = unwrap_model(model)
#         model_module.set_sample_config(config=sampled_config)

#         images = images.to(device, non_blocking=True)
#         output = model_module(images)

#     import torch
#     import numpy as np
#     import matplotlib.pyplot as plt
#     import seaborn as sns
#     from sklearn.metrics.pairwise import cosine_similarity

#     # 1. Feature map 리스트를 Tensor로 변환 (각 feature map을 Flatten)
#     flattened_features = [f[:,:].view(f.shape[0], -1).cpu().detach().numpy() for f in feature_maps]  # (N, D) -> (D,)

#     # 2. Similarity Matrix 계산 (코사인 유사도)
#     sim_matrix = np.zeros((len(flattened_features), len(flattened_features)))

#     for i in range(len(flattened_features)):
#         for j in range(len(flattened_features)):
#             X = flattened_features[i]
#             Y = flattened_features[j]
            
#             # Gram matrix (linear kernel)
#             K = gram_linear(X)
#             L = gram_linear(Y)
            
#             # Compute CKA
#             sim_matrix[i, j] = centered_kernel_alignment(K, L)

#     print(torch.tensor(sim_matrix))
#     # 3. 히트맵 그리기
#     plt.figure(figsize=(6, 5))
#     sns.heatmap(sim_matrix, annot=True, cmap="coolwarm", fmt=".2f")
#     plt.title("Feature Map Similarity (Cosine)")
#     plt.xlabel("Candidate Index")
#     plt.ylabel("Candidate Index")
#     plt.savefig("feature_map_similarity.pdf")

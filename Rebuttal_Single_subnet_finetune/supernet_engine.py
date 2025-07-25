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


def observe_featmap_sim(images, model, device):
    cands = []
    cands.append((12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 240))
    cands.append((12, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 240))
    cands.append((13, 3.5, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 240))
    cands.append((13, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 240))
    cands.append((14, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 4, 240))
    cands.append((14, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 4, 4, 3, 4, 240))

    feature_maps = []
    def hook_fn(module, input, output):
        feature_maps.append(output)

    hook = model.norm.register_forward_hook(hook_fn)

    model.eval()
    for i, cand in enumerate(cands):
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



# def observe_featmap_sim(images, model, device):

#     def centered_kernel_alignment(K, L):
#         """Computes CKA similarity between two Gram matrices."""
#         def hsic(K, L):
#             return np.trace(K @ L) / (np.linalg.norm(K, 'fro') * np.linalg.norm(L, 'fro'))
        
#         return hsic(K, L)

#     def gram_linear(X):
#         """Computes the linear kernel Gram matrix."""
#         return X @ X.T

#     cands = []
#     cands.append((12, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 3, 240))
#     cands.append((12, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 240))
#     cands.append((13, 3.5, 4, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 4, 3, 3, 240))
#     cands.append((13, 3.5, 4, 4, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 240))
#     cands.append((14, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 4, 4, 4, 4, 4, 4, 3, 3, 4, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 4, 240))
#     cands.append((14, 3.5, 3.5, 3.5, 3.5, 4, 3.5, 4, 4, 4, 4, 4, 4, 3.5, 4, 3, 3, 3, 3, 3, 3, 3, 4, 4, 3, 4, 4, 3, 4, 240))

#     feature_maps = []
#     def hook_fn(module, input, output):
#         feature_maps.append(output)

#     hook = model.norm.register_forward_hook(hook_fn)

#     model.eval()
#     for i, cand in enumerate(cands):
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

#     # 3. 히트맵 그리기
#     plt.figure(figsize=(6, 5))
#     sns.heatmap(sim_matrix, annot=True, cmap="coolwarm", fmt=".2f")
#     plt.title("Feature Map Similarity (Cosine)")
#     plt.xlabel("Candidate Index")
#     plt.ylabel("Candidate Index")
#     plt.savefig("feature_map_similarity.pdf")

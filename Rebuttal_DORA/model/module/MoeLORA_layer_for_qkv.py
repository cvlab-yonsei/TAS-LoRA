import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from model.utils import orthogonal_regularization

class MixtureOfLoRA_for_qkv(nn.Module):
    def __init__(self, original_layer, ranks):
        super(MixtureOfLoRA_for_qkv, self).__init__()
        self.original_layer = original_layer
        self.ranks = ranks
        self.num_experts = len(ranks)

        self.lora_a = nn.ParameterList([
            nn.Parameter(torch.randn(rank, original_layer.in_features)) for rank in ranks
        ])
        self.lora_b = nn.ParameterList([
            nn.Parameter(torch.randn(original_layer.out_features, rank)) for rank in ranks
        ])

        self.alpha = 1.0

        # input_dim and output_dim indicate the current sampled size
        self.sample_in_dim = None
        self.sample_out_dim = None

        self.samples = {}
        self.lora_outputs = {}

        self.similarity = None
        self.original_lora_ratio = None


        self.observe_lora_output = False

        self.profiling = False

        self.expert_weights = None
        self.orthogonal_loss = None

        self.m = nn.Parameter(torch.ones(1, original_layer.in_features))

        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_a[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_b[i])
            self.original_layer.weight.requires_grad = False

    def profile(self, mode=True):
        self.profiling = mode

    def sample_parameters(self, resample=False):
        if self.profiling or resample:
            return self._sample_parameters()
        return self.samples

    def set_sample_config(self, sample_in_dim, sample_out_dim):
        self.sample_in_dim = sample_in_dim
        self.sample_out_dim = sample_out_dim

        self._sample_parameters()

        
    def _sample_parameters(self):
        self.samples['weights_a'] = [sample_weight(a, self.sample_in_dim, rank) for a, rank in zip(self.lora_a, self.ranks)]
        self.samples['weights_b'] = [sample_weight(b, rank, self.sample_out_dim) for b, rank in zip(self.lora_b, self.ranks)]

        self.original_layer.samples['weight'] = sample_weight(self.original_layer.weight, self.sample_in_dim, self.sample_out_dim)
        self.original_layer.samples['bias'] = self.original_layer.bias
        self.original_layer.sample_scale = self.original_layer.super_out_dim/self.sample_out_dim
        if self.original_layer.bias is not None:
            self.original_layer.samples['bias'] = sample_bias(self.original_layer.bias, self.sample_out_dim)

        self.samples['m'] = self.m[:, :self.sample_in_dim]

        return self.samples

    def forward(self, x):

            # print(2)
        expert_weights = self.expert_weights
        # print(expert_weights)

        # Calculate lora_weights for each expert
        lora_weights = []
        for i in range(self.num_experts):
            # print(self.samples['weights_a'][i].shape, self.samples['weights_b'][i].shape)
            lora_weight = self.samples['weights_b'][i] @ self.samples['weights_a'][i] / self.ranks[i]  # Shape: (out_features, in_features)
            # print(lora_weight.shape)
            lora_weights.append(lora_weight)

        # Calculate weighted sum of the lora_weights
        weighted_lora_weight = torch.zeros_like(lora_weights[0])
        for i in range(self.num_experts):
            # print(expert_weights[i].shape, lora_weights[i].shape)
            # print(expert_weights[i])
            weighted_lora_weight += expert_weights[i] * lora_weights[i]

        W_0 = self.original_layer.samples['weight']
         # 분자 계산: W_0 + weighted_ΔW
        numerator = W_0 + weighted_lora_weight
        
        # 분모 계산: ||W_0 + weighted_ΔW||
        denominator = torch.norm(numerator, p=2, dim=0, keepdim=True).clamp(min=1e-6)
        
        magnitude = self.samples['m'] * torch.norm(W_0, p=2, dim=0, keepdim=True).clamp(min=1e-6)

        final_weight = magnitude * (numerator / denominator)  # Shape: (out_features, in_features)

        return F.linear(x, final_weight, self.original_layer.samples.get('bias'))


def sample_weight(weight, sample_in_dim, sample_out_dim):

    sample_weight = weight[:, :sample_in_dim]
    sample_weight = torch.cat([sample_weight[i:sample_out_dim:3, :] for i in range(3)], dim =0)

    return sample_weight


def sample_bias(bias, sample_out_dim):
    sample_bias = bias[:sample_out_dim]

    return sample_bias
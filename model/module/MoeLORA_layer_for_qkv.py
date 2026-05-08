import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MixtureOfLoRA_for_qkv(nn.Module):
    """Mixture of LoRA experts for QKV projection layers.

    Same idea as MixtureOfLoRA_for_linear but with interleaved Q/K/V
    sampling in the weight matrix.
    """

    def __init__(self, original_layer, ranks):
        super().__init__()
        assert len(set(ranks)) == 1, \
            "All expert ranks must be identical for efficient LoRA computation"

        self.original_layer = original_layer
        self.ranks = ranks
        self.num_experts = len(ranks)
        self.rank = ranks[0]

        self.lora_a = nn.ParameterList([
            nn.Parameter(torch.randn(rank, original_layer.in_features))
            for rank in ranks
        ])
        self.lora_b = nn.ParameterList([
            nn.Parameter(torch.randn(original_layer.out_features, rank))
            for rank in ranks
        ])

        self.alpha = 1.0
        self.sample_in_dim = None
        self.sample_out_dim = None
        self.samples = {}
        self.expert_weights = None

        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_a[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_b[i])
            self.original_layer.weight.requires_grad = False

    def set_sample_config(self, sample_in_dim, sample_out_dim):
        self.sample_in_dim = sample_in_dim
        self.sample_out_dim = sample_out_dim
        self._sample_parameters()

    def _sample_parameters(self):
        self.samples['weights_a'] = [
            sample_weight(a, self.sample_in_dim, r)
            for a, r in zip(self.lora_a, self.ranks)
        ]
        self.samples['weights_b'] = [
            sample_weight(b, r, self.sample_out_dim)
            for b, r in zip(self.lora_b, self.ranks)
        ]

        self.original_layer.samples['weight'] = sample_weight(
            self.original_layer.weight, self.sample_in_dim, self.sample_out_dim)
        self.original_layer.samples['bias'] = self.original_layer.bias
        self.original_layer.sample_scale = (
            self.original_layer.super_out_dim / self.sample_out_dim)
        if self.original_layer.bias is not None:
            self.original_layer.samples['bias'] = sample_bias(
                self.original_layer.bias, self.sample_out_dim)
        return self.samples

    def forward(self, x):
        expert_weights = self.expert_weights

        # Blend low-rank factors using expert weights (never materialises full matrix)
        weighted_a = expert_weights[0] * self.samples['weights_a'][0]
        weighted_b = expert_weights[0] * self.samples['weights_b'][0]
        for i in range(1, self.num_experts):
            weighted_a = weighted_a + expert_weights[i] * self.samples['weights_a'][i]
            weighted_b = weighted_b + expert_weights[i] * self.samples['weights_b'][i]

        # Sequential multiply through low-rank bottleneck
        lora_output = F.linear(F.linear(x, weighted_a), weighted_b) / self.rank

        original_output = self.original_layer(x)
        return original_output + lora_output * self.alpha


def sample_weight(weight, sample_in_dim, sample_out_dim):
    """Sample weight with interleaved Q/K/V slicing."""
    sample_weight = weight[:, :sample_in_dim]
    sample_weight = torch.cat(
        [sample_weight[i:sample_out_dim:3, :] for i in range(3)], dim=0)
    return sample_weight


def sample_bias(bias, sample_out_dim):
    return bias[:sample_out_dim]

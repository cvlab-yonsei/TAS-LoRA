import torch
import torch.nn as nn
import torch.nn.functional as F
import math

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

        self.profiling = False

        self.expert_weights = None

        self.is_merged = False
        self.merged_weight = None
        self.merged_bias = None

        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_a[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_b[i])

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

        return self.samples

    def forward(self, x):
        if self.is_merged:
            return F.linear(x, self.merged_weight, self.merged_bias)
        
        else:

            expert_weights = self.expert_weights
            # print(expert_weights)

            # Calculate lora_weights for each expert
            lora_weights = []
            for i in range(self.num_experts):
                # print(self.samples['weights_a'][i].shape, self.samples['weights_b'][i].shape)
                lora_weight = self.samples['weights_a'][i].T @ self.samples['weights_b'][i].T / self.ranks[i] # Shape: (in_features, out_features)
                # print(lora_weight.shape)
                lora_weights.append(lora_weight)

            # Calculate weighted sum of the lora_weights
            weighted_lora_weight = torch.zeros_like(lora_weights[0])
            for i in range(self.num_experts):
                # print(expert_weights[i].shape, lora_weights[i].shape)
                # print(expert_weights[i])
                weighted_lora_weight += expert_weights[i] * lora_weights[i]

            # Compute the LoRA output
            lora_output = F.linear(x, weighted_lora_weight.T) # Shape: (batch_size, out_features)
            

            return self.original_layer(x) + lora_output * self.alpha
    
    def get_merged_weights(self):
        self.merged_weight = self.original_layer.samples['weight'].detach().clone()
        self.merged_bias = self.original_layer.samples['bias'].detach().clone()

        for i in range(self.num_experts):
            # print device
            # print(self.samples['weights_a'][i].device, self.samples['weights_b'][i].device, self.expert_weights[i].device)

            self.merged_weight += (self.samples['weights_a'][i].T @ self.samples['weights_b'][i].T).T / self.ranks[i] * self.expert_weights[i]

        self.is_merged = True


def sample_weight(weight, sample_in_dim, sample_out_dim):

    sample_weight = weight[:, :sample_in_dim]
    sample_weight = torch.cat([sample_weight[i:sample_out_dim:3, :] for i in range(3)], dim =0)

    return sample_weight


def sample_bias(bias, sample_out_dim):
    sample_bias = bias[:sample_out_dim]

    return sample_bias
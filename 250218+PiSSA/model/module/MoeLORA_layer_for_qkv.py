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

        self.register_buffer('similarity', None)
        self.original_lora_ratio = None


        self.observe_lora_output = False

        self.profiling = False

        self.expert_weights = None
        self.orthogonal_loss = None

        self.register_buffer('merged_weights', None)

        self.reset_parameters()

    def reset_parameters(self):
        origin_weight = self.original_layer.weight.detach().clone()
        self.tmp_weight = origin_weight.clone()
        U, S, V = torch.svd(origin_weight)


        # Slice U and V to match the shapes as in full_matrices=False
        U = U[:, :S.size(0)]  # Keep only the first k columns of U
        Vh = V[:, :S.size(0)].T  # Transpose V and take first k rows)
        num_singular_values = min(origin_weight.shape)
        cutoff = self.ranks[0]

        # U_p = U[:, :cutoff]
        # S_p = S[:cutoff]
        # Vh_p = Vh[:cutoff, :]

        for i in range(self.num_experts):
            U_p = U[:, :cutoff]
            S_p = S[:cutoff]
            Vh_p = Vh[:cutoff, :]


            self.lora_a[i].data = (torch.diag(torch.sqrt(S_p)) @ Vh_p)
            self.lora_b[i].data = (U_p @ torch.diag(torch.sqrt(S_p)))

        self.original_layer.weight.data = origin_weight - (U_p @ torch.diag(S_p) @ Vh_p)

        # freeze the original layer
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
        self.samples['weights_a'] = [sample_weight_for_lora_a(a, self.sample_in_dim, rank) for a, rank in zip(self.lora_a, self.ranks)]
        # self.samples['weights_a'] = [sample_weight(a, self.sample_in_dim, rank) for a, rank in zip(self.lora_a, self.ranks)]
        self.samples['weights_b'] = [sample_weight(b, rank, self.sample_out_dim) for b, rank in zip(self.lora_b, self.ranks)]

        self.original_layer.samples['weight'] = sample_weight(self.original_layer.weight, self.sample_in_dim, self.sample_out_dim)
        self.original_layer.samples['bias'] = self.original_layer.bias
        self.original_layer.sample_scale = self.original_layer.super_out_dim/self.sample_out_dim
        if self.original_layer.bias is not None:
            self.original_layer.samples['bias'] = sample_bias(self.original_layer.bias, self.sample_out_dim)

        return self.samples

    def forward(self, x):
        # expert_weights = F.softmax(self.gate(x), dim=-1)  # Shape: (batch_size, num_experts)
        if self.observe_lora_output:
            # print(1)
            expert_weights = self.expert_weights
            batch_size = x.size(0)
            
            original_output = self.original_layer(x) 
            # Calculate lora_weights for each expert
            lora_outputs = []
            # original_lora_ratio = []
            lora_outputs.append(original_output)
            for i in range(self.num_experts):
                lora_weight = self.samples['weights_a'][i].T @ self.samples['weights_b'][i].T  # Shape: (in_features, out_features)
                lora_output = F.linear(x, lora_weight.T)  # Shape: (batch_size, out_features)
                lora_outputs.append(lora_output)  # Collect outputs of each expert
                
            
            sim_list = np.zeros((len(lora_outputs), len(lora_outputs)))

            for i in range(len(lora_outputs)):
                for j in range(self.num_experts):
                    sim_list[i, j] = torch.nn.functional.cosine_similarity(lora_outputs[i].view(batch_size, -1), lora_outputs[j].view(batch_size, -1), dim=1).abs().mean().item()

            self.similarity = torch.tensor(sim_list)

            


            # Calculate the weighted sum of the lora_outputs
            weighted_lora_output = torch.zeros_like(lora_outputs[0])
            for i in range(self.num_experts):
                weighted_lora_output += expert_weights[i] * lora_outputs[i+1]

            self.original_lora_ratio = weighted_lora_output.norm()/original_output.norm()
            # Compute the final output
            return original_output + weighted_lora_output * self.alpha
            
        else:
            # print(2)
            expert_weights = self.expert_weights
            # print(expert_weights)

            # Calculate lora_weights for each expert
            lora_weights = []
            for i in range(self.num_experts):
                # print(self.samples['weights_a'][i].shape, self.samples['weights_b'][i].shape)
                lora_weight = self.samples['weights_a'][i].T @ self.samples['weights_b'][i].T  # Shape: (in_features, out_features)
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

            original_output = self.original_layer(x)  # Shape: (batch_size, out_features)

            return original_output + lora_output * self.alpha

    def merge_weights(self):
        original_weight = self.original_layer.weight
        expert_weights = self.expert_weights

        if expert_weights is None:
            self.merged_weights = original_weight

        else:
            lora_weights = []
            for i in range(self.num_experts):
                # print(self.samples['weights_a'][i].shape, self.samples['weights_b'][i].shape)
                lora_weight = self.lora_b[i] @ self.lora_a[i] / self.ranks[i]

                # print(lora_weight.shape)
                lora_weights.append(lora_weight)

            # Calculate weighted sum of the lora_weights
            weighted_lora_weight = torch.zeros_like(lora_weights[0])
            for i in range(self.num_experts):
                # print(expert_weights[i].shape, lora_weights[i].shape)
                # print(expert_weights[i])
                weighted_lora_weight += expert_weights[i] * lora_weights[i]

            self.merged_weights = original_weight + weighted_lora_weight * self.alpha

def sample_weight(weight, sample_in_dim, sample_out_dim):

    sample_weight = weight[:, :sample_in_dim]
    sample_weight = torch.cat([sample_weight[i:sample_out_dim:3, :] for i in range(3)], dim =0)

    return sample_weight


def sample_bias(bias, sample_out_dim):
    sample_bias = bias[:sample_out_dim]

    return sample_bias

def sample_weight_for_lora_a(weight, sample_in_dim, sample_out_dim):

    sample_weight = weight[:, :sample_in_dim]
    sample_weight = sample_weight[:sample_out_dim, :]

    return sample_weight

def recover_weight(sample_weight, sample_in_dim, sample_out_dim):
    """
    Recover the original weight from the sampled weight.

    Args:
        sample_weight (torch.Tensor): Sampled weight tensor.
        sample_in_dim (int): Sampled input dimension.
        sample_out_dim (int): Sampled output dimension.

    Returns:
        torch.Tensor: Recovered original weight.
    """
    # Initialize an empty weight tensor with the original dimensions
    original_weight = torch.zeros(sample_out_dim, sample_in_dim, device=sample_weight.device, dtype=sample_weight.dtype)

    # Reverse the slicing and concatenation logic
    index = 0
    for i in range(3):
        for j in range(i, sample_out_dim, 3):
            original_weight[j, :] = sample_weight[index, :]
            index += 1

    return original_weight
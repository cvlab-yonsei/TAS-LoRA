import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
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

        if original_layer.bias is not None:
            self.lora_biases = nn.ParameterList([
                nn.Parameter(torch.zeros(original_layer.out_features)) for _ in ranks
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

        self.reset_parameters()

    def reset_parameters(self):
        # Target norm for the combined LoRA weights
        target_norm = self.original_layer.weight.norm()  # Use the norm of the original weight as the target norm
        bias_std = self.original_layer.bias.std() if self.original_layer.bias is not None else 0.0
        for i in range(self.num_experts):
            rank = self.ranks[i]
            in_features = self.original_layer.in_features
            out_features = self.original_layer.out_features

            # Calculate numel for LoRA_a and LoRA_b
            numel_AB = rank * in_features * out_features

            # Calculate the combined std
            combined_std = (target_norm / math.sqrt(numel_AB))

            # Distribute the combined std equally to lora_a and lora_b
            std_a = combined_std**0.5  # LoRA_a std
            std_b = combined_std**0.5  # LoRA_b std

            # Initialize LoRA_a and LoRA_b with the calculated std
            nn.init.normal_(self.lora_a[i], mean=0.0, std=std_a)
            nn.init.normal_(self.lora_b[i], mean=0.0, std=std_b)

            if self.original_layer.bias is not None:
                # uniform initialization for bias
                nn.init.uniform_(self.lora_biases[i], -bias_std, bias_std)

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
            self.samples['lora_biases'] = [sample_bias(b, self.sample_out_dim) for b in self.lora_biases]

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
                lora_output = F.linear(x, lora_weight.T, bias=self.samples['lora_biases'][i]) # Shape: (batch_size, out_features)
                lora_outputs.append(lora_output)  # Collect outputs of each expert
                
            
            sim_list = np.zeros((len(lora_outputs), len(lora_outputs)))

            for i in range(len(lora_outputs)):
                for j in range(self.num_experts):
                    sim_list[i, j] = torch.nn.functional.cosine_similarity(lora_outputs[i].view(batch_size, -1), lora_outputs[j].view(batch_size, -1), dim=1).abs().mean().item()

            self.similarity = sim_list

            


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
                lora_weight = self.samples['weights_a'][i].T @ self.samples['weights_b'][i].T   # Shape: (in_features, out_features)
                # print(lora_weight.shape)
                lora_weights.append(lora_weight)

            # Calculate weighted sum of the lora_weights
            weighted_lora_weight = torch.zeros_like(lora_weights[0])
            weighted_lora_bias = torch.zeros_like(self.samples['lora_biases'][0])
            for i in range(self.num_experts):
                # print(expert_weights[i].shape, lora_weights[i].shape)
                # print(expert_weights[i])
                weighted_lora_weight += expert_weights[i] * lora_weights[i]
                weighted_lora_bias += expert_weights[i] * self.samples['lora_biases'][i]

            # Compute the LoRA output
            lora_output = F.linear(x, weighted_lora_weight.T, bias = weighted_lora_bias) # Shape: (batch_size, out_features)
            

            return self.original_layer(x) + lora_output * self.alpha


def sample_weight(weight, sample_in_dim, sample_out_dim):

    sample_weight = weight[:, :sample_in_dim]
    sample_weight = torch.cat([sample_weight[i:sample_out_dim:3, :] for i in range(3)], dim =0)

    return sample_weight


def sample_bias(bias, sample_out_dim):
    sample_bias = bias[:sample_out_dim]

    return sample_bias
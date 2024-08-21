import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .fourier_embedder import FourierEmbedder

class base_MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers = 2):
        super(base_MLP, self).__init__()
        # self.num_layers = num_layers
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList([])
        for i in range(num_layers):
            if i == 0:
                self.layers.append(nn.Linear(input_dim, hidden_dim))
            elif i == num_layers - 1:
                self.layers.append(nn.Linear(hidden_dim, output_dim))
            else:
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))

    def forward(self, x):
        for i in range(len(self.layers)-1):
            # print(x.dtype)
            # print(self.layers[i].weight.dtype)
            x = self.layers[i](x)
            x = torch.relu(x)
        x = self.layers[-1](x)
        return x


class Router(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers=2, hidden_dim=128, num_experts = 5, num_encoding_functions=10, include_input=True):
        super(Router, self).__init__()
        # self.num_layers = num_layers
        if include_input:
            in_dim = input_dim * (1 + 2 * num_encoding_functions)
        else:
            in_dim = input_dim * (2 * num_encoding_functions)

        self.fourier_embedder = FourierEmbedder(num_encoding_functions=num_encoding_functions, include_input=include_input)

        self.mlp_ratio_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = hidden_dim, num_layers = num_layers)
        self.num_heads_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = hidden_dim, num_layers = num_layers)
        self.embed_dim_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = hidden_dim, num_layers = num_layers)

        self.aggregator = base_MLP(input_dim = output_dim* 3 , output_dim = num_experts, hidden_dim = hidden_dim * 3, num_layers = num_layers)
        
    def forward(self, config, T):
        # config = {'mlp_ratio': [0.1, 0.2, 0.3], 'num_heads': [1, 2, 3], 'embed_dim': [1, 2, 3]}
        mlp_ratio = config['mlp_ratio']
        num_heads = config['num_heads']
        embed_dim = config['embed_dim']

        mlp_ratio = self.fourier_embedder(mlp_ratio)
        num_heads = self.fourier_embedder(num_heads)
        embed_dim = self.fourier_embedder(embed_dim)

        mlp_ratio = self.mlp_ratio_encoder(mlp_ratio)
        num_heads = self.num_heads_encoder(num_heads)
        embed_dim = self.embed_dim_encoder(embed_dim)

        # ConcaT the three features
        x = torch.cat([mlp_ratio, num_heads, embed_dim], dim=-1)
        # x = torch.relu(x)
        x = self.aggregator(x)
        
        x = torch.softmax(x/T, dim=-1)
        # print(x)
        return x
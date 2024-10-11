import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class base_MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(base_MLP, self).__init__()
        # self.num_layers = num_layers
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim, bias = False)]
            + [nn.Linear(hidden_dim, output_dim, bias = False)]
        )

    def forward(self, x):
        for i in range(len(self.layers)-1):
            # print(x.dtype)
            # print(self.layers[i].weight.dtype)
            x = self.layers[i](x)
            x = torch.relu(x)
        x = self.layers[-1](x)
        return x


class Router(nn.Module):
    def __init__(self, input_dim, output_dim, num_layers=2, hidden_dim=128, num_experts = 5, topk = 5):
        super(Router, self).__init__()
        # self.num_layers = num_layers
        self.mlp_ratio_encoder = base_MLP(input_dim = input_dim , output_dim = output_dim, hidden_dim = 128)
        self.num_heads_encoder = base_MLP(input_dim = input_dim , output_dim = output_dim, hidden_dim = 128)
        self.embed_dim_encoder = base_MLP(input_dim = input_dim , output_dim = output_dim, hidden_dim = 128)

        self.aggregator = base_MLP(input_dim = output_dim , output_dim = num_experts, hidden_dim = 128)
        self.topk = topk

        
    def forward(self, config, T):
        # config = {'mlp_ratio': [0.1, 0.2, 0.3], 'num_heads': [1, 2, 3], 'embed_dim': [1, 2, 3]}
        mlp_ratio = self.mlp_ratio_encoder(config['mlp_ratio'])
        num_heads = self.num_heads_encoder(config['num_heads'])
        embed_dim = self.embed_dim_encoder(config['embed_dim'])

        x = mlp_ratio + num_heads + embed_dim
        # x = torch.relu(x)
        x = self.aggregator(x)

        topk_vals, topk_indices = torch.topk(x, self.topk, dim=-1)
        x = torch.ones_like(x) * float('-inf')
        x.scatter_(dim=-1, index=topk_indices, src=topk_vals)

        
        x = torch.softmax(x/T, dim=-1)
        # print(x)
        return x
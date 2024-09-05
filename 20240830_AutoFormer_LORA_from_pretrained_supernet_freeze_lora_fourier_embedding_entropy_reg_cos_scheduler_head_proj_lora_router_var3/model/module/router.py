<<<<<<< HEAD
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .fourier_embedder import FourierEmbedder

class base_MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(base_MLP, self).__init__()
        # self.num_layers = num_layers
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim)]
            + [nn.Linear(hidden_dim, output_dim)]
        )
        # self.bn1 = nn.BatchNorm1d(hidden_dim)


    def forward(self, x):
        for i in range(len(self.layers)-1):
            # print(x.dtype)
            # print(self.layers[i].weight.dtype)
            x = self.layers[i](x)
            # x = self.bn1(x)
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

        self.mlp_ratio_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = 128)
        self.num_heads_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = 128)
        self.embed_dim_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = 128)

        self.aggregator = base_MLP(input_dim = output_dim , output_dim = num_experts, hidden_dim = 128)
        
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

        x = mlp_ratio + num_heads + embed_dim
        # x = torch.relu(x)
        x = self.aggregator(x)
        
        x = torch.softmax(x/T, dim=-1)
        # print(x)
        return x
||||||| merged common ancestors
=======
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .fourier_embedder import FourierEmbedder

class base_MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128, layer_embed_num=21):
        super(base_MLP, self).__init__()
        # self.num_layers = num_layers
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim)]
            + [nn.Linear(hidden_dim, output_dim)]
        )

        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, layer_embedding):
        for i in range(len(self.layers)-1):
            # print(x.dtype)
            # print(self.layers[i].weight.dtype)
            x = self.layers[i](x) + self.fc1(layer_embedding)
            x = torch.relu(x)
        x = self.layers[-1](x) + self.fc2(layer_embedding)
        return x
    
class aggregator(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(aggregator, self).__init__()
        # self.num_layers = num_layers
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim)]
            + [nn.Linear(hidden_dim, output_dim)]
        )

    def forward(self, x):
        for i in range(len(self.layers)-1):
            # print(x.dtype)
            # print(self.layers[i].weight.dtype)
            x = self.layers[i](x)
            x = torch.relu(x)
        x = self.layers[-1](x)
        return x


class layer_embedder(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(layer_embedder, self).__init__()
        # self.num_layers = num_layers
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim)]
            + [nn.Linear(hidden_dim, output_dim)]
        )

    def forward(self, x):
        for i in range(len(self.layers)-1):
            # print(x.dtype)
            # print(self.layers[i].weight.dtype)
            x = self.layers[i](x)
            # silu
            x = x * torch.sigmoid(x)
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

        self.mlp_ratio_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = hidden_dim)
        self.num_heads_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = hidden_dim)
        self.embed_dim_encoder = base_MLP(input_dim = in_dim , output_dim = output_dim, hidden_dim = hidden_dim)
        self.layer_num_encoder = layer_embedder(input_dim = 21 , output_dim = hidden_dim, hidden_dim = hidden_dim)

        self.aggregator = aggregator(input_dim = output_dim , output_dim = num_experts, hidden_dim = hidden_dim)
        
    def forward(self, config, T):
        # config = {'mlp_ratio': [0.1, 0.2, 0.3], 'num_heads': [1, 2, 3], 'embed_dim': [1, 2, 3]}
        mlp_ratio = config['mlp_ratio']
        num_heads = config['num_heads']
        embed_dim = config['embed_dim']
        num_layer = config['layer_num'] 
        num_layer = torch.tensor([num_layer], device = mlp_ratio.device)
        
        mlp_ratio = self.fourier_embedder(mlp_ratio)
        num_heads = self.fourier_embedder(num_heads)
        embed_dim = self.fourier_embedder(embed_dim)

        num_layer = self.fourier_embedder(num_layer)
        num_layer = self.layer_num_encoder(num_layer)

        mlp_ratio = self.mlp_ratio_encoder(mlp_ratio, num_layer)
        num_heads = self.num_heads_encoder(num_heads, num_layer)
        embed_dim = self.embed_dim_encoder(embed_dim, num_layer)
        

        x = mlp_ratio + num_heads + embed_dim
        # x = torch.relu(x)
        x = self.aggregator(x)
        
        x = torch.softmax(x/T, dim=-1)
        return x
>>>>>>> rev

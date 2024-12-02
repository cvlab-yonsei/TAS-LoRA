import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Router(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_experts, num_blocks):
        """
        input_dim: 각 레이어의 파라미터 (qkv-dim, mlp ratio, head num 등)의 차원
        hidden_dim: LSTM의 hidden state 차원
        num_experts: 선택할 expert의 개수
        num_layers: LSTM 레이어 개수
        """
        super(Router, self).__init__()
        
        # self.embedding = nn.Embedding(3, embedding_dim)  # 각 레이어의 파라미터를 hidden_dim 차원으로 embedding
        self.embedding_mlp_ratio = nn.Embedding(3, embedding_dim)
        self.embedding_head_num = nn.Embedding(3, embedding_dim)
        self.embedding_embed_dim = nn.Embedding(3, embedding_dim)
        self.embedding_depth = nn.Embedding(3, embedding_dim)

        self.lstm = nn.LSTM(embedding_dim * 4, hidden_dim, num_layers = 1, batch_first=True, bidirectional = False, bias = False)  # LSTM으로 layer sequence를 처리
        # self.fc = nn.Linear(hidden_dim, num_experts)  # Expert weight를 출력하기 위한 fully connected layer
        num_modules = 4
        self.weight = nn.Parameter(torch.zeros(num_modules, num_blocks, hidden_dim, num_experts))
        self.weight_for_classifer = nn.Parameter(torch.zeros(1, hidden_dim, num_experts))
        # init weight
        # stdv = 1. / math.sqrt(self.weight.size(1))
        # self.weight.data.uniform_(-stdv, stdv)
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.weight_for_classifer)
        
    def forward(self, layer_inputs, T):
        """
        layer_inputs: 각 레이어의 파라미터 정보, shape: (batch_size, num_layers, input_dim)
        """
        num_blocks = layer_inputs.shape[1]


        embed_mlp_ratio = self.embedding_mlp_ratio(layer_inputs[..., 0])
        embed_head_num = self.embedding_head_num(layer_inputs[..., 1])
        embed_embed_dim = self.embedding_embed_dim(layer_inputs[..., 2])
        embed_depth = self.embedding_depth(layer_inputs[..., 3])
        embed = torch.cat([embed_mlp_ratio, embed_head_num, embed_embed_dim, embed_depth], dim=-1)

        embed = embed.view(1, num_blocks, -1)
        # print(embed.shape)
        # LSTM으로 layer sequence를 처리
        lstm_out, (hn, cn) = self.lstm(embed)  # lstm_out의 shape: (batch_size, num_layers, hidden_dim)
        # print(lstm_out.shape)
        expert_weights_for_classifier = torch.matmul(hn, self.weight_for_classifer) # shape: (batch_size, num_layers, num_experts)
        expert_weights_for_classifier = torch.softmax(expert_weights_for_classifier/T, dim=-1) 
        
        # 각 레이어마다 expert weight를 계산
        # expert_weights = self.fc(lstm_out)  # shape: (batch_size, num_layers, num_experts)
        expert_weights = torch.einsum('bsh,mshn->bmsn', lstm_out, self.weight[:,:num_blocks,:,:]) # shape: (batch_size, num_modules, num_layers, num_experts)
        expert_weights = torch.softmax(expert_weights / T, dim=-1) # ["attn.proj", "attn.qkv", "fc1", "fc2"]

        # print(expert_weights.shape)
        # expert_weights = torch.matmul(lstm_out, self.weight)
        

        return expert_weights, expert_weights_for_classifier
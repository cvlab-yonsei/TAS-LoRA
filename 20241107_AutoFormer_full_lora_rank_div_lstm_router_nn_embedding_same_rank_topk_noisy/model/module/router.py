import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Router(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_experts, num_layers, topk):
        """
        input_dim: 각 레이어의 파라미터 (qkv-dim, mlp ratio, head num 등)의 차원
        hidden_dim: LSTM의 hidden state 차원
        num_experts: 선택할 expert의 개수
        num_layers: LSTM 레이어 개수
        """
        super(Router, self).__init__()
        
        self.embedding = nn.Embedding(3, embedding_dim)  # 각 레이어의 파라미터를 hidden_dim 차원으로 embedding
        self.lstm = nn.LSTM(embedding_dim * 4, hidden_dim, num_layers = 1, batch_first=True, bidirectional = False, bias = False)  # LSTM으로 layer sequence를 처리
        # self.fc = nn.Linear(hidden_dim, num_experts)  # Expert weight를 출력하기 위한 fully connected layer
        self.weight = nn.Parameter(torch.zeros(num_layers, hidden_dim, num_experts))
        self.w_noise = nn.Parameter(torch.zeros(num_layers, hidden_dim, num_experts))
        self.softplus = nn.Softplus()

        self.topk = topk
        # init weight
        # stdv = 1. / math.sqrt(self.weight.size(1))
        # self.weight.data.uniform_(-stdv, stdv)
        
    def forward(self, layer_inputs, T):
        """
        layer_inputs: 각 레이어의 파라미터 정보, shape: (batch_size, num_layers, input_dim)
        """
        noise_epsilon = 1e-2
        num_layers = layer_inputs.shape[1]
        embed = self.embedding(layer_inputs)
        embed = embed.view(1, num_layers, -1)
        # print(embed.shape)
        # LSTM으로 layer sequence를 처리
        lstm_out, (hn, cn) = self.lstm(embed)  # lstm_out의 shape: (batch_size, num_layers, hidden_dim)
        # print(lstm_out.shape)
        
        # 각 레이어마다 expert weight를 계산
        # expert_weights = self.fc(lstm_out)  # shape: (batch_size, num_layers, num_experts)
        clean_logits = torch.matmul(lstm_out, self.weight) # shape: (batch_size, num_layers, num_experts)
        # print(expert_weights.shape)
        # expert_weights = torch.matmul(lstm_out, self.weight)

        # topk expert를 선택
        clean_logits = clean_logits.view(-1, num_layers, clean_logits.shape[-1]) # shape: (batch_size, num_layers, num_experts)

        if self.training:
            raw_noise_stddev = torch.matmul(lstm_out, self.w_noise)
            noise_stddev = ((self.softplus(raw_noise_stddev) + noise_epsilon))
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits

        else:
            logits = clean_logits

        topk_vals, topk_indices = logits.topk(self.topk, dim=-1)
        x = torch.ones_like(logits) * float('-inf')
        x.scatter_(-1, topk_indices, topk_vals)

        # print(topk_indices)
        # print(~topk_indices)
        # topk가 아닌 value들은 -inf로 만들어 softmax 결과에 영향을 주지 않도록 함
        # expert_weights[~topk_indices] = float('-inf')

        
        
        # Softmax를 통해 확률 형태로 변환
        expert_weights = torch.softmax(x/T, dim=-1)  # 각 레이어에서 expert weight를 확률로 변환
        
        return expert_weights
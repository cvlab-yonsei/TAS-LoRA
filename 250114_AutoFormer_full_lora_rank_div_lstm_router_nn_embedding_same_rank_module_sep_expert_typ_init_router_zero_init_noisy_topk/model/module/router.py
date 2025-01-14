import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Router(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_experts, num_blocks, topk, is_noisy):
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
        self.weight_for_classifier = nn.Parameter(torch.zeros(1, hidden_dim, num_experts))

        if is_noisy:
            self.noise_stddev = nn.Parameter(torch.zeros(num_modules, num_blocks, hidden_dim, num_experts))
            self.noise_stddev_for_classifier = nn.Parameter(torch.zeros(1, hidden_dim, num_experts))
        
        else:
            self.register_buffer('noise_stddev', torch.zeros(num_modules, num_blocks, hidden_dim, num_experts))
            self.register_buffer('noise_stddev_for_classifier', torch.zeros(1, hidden_dim, num_experts))

        # Softplus activation for noise stddev
        self.softplus = nn.Softplus()

        # Top-k parameter
        self.topk = topk

        # Xavier initialization
        # nn.init.xavier_normal_(self.weight)
        # nn.init.xavier_normal_(self.weight_for_classifer)
        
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
        
        
        # 각 레이어마다 expert weight를 계산
        # expert_weights = self.fc(lstm_out)  # shape: (batch_size, num_layers, num_experts)
        clean_logits = torch.einsum('bsh,mshn->bmsn', lstm_out, self.weight[:,:num_blocks,:,:]) # shape: (batch_size, num_modules, num_layers, num_experts)
        clean_logits_classifier = torch.matmul(hn, self.weight_for_classifier)

        if self.training:
            raw_noise_stddev = torch.einsum('bsh,mshn->bmsn', lstm_out, self.noise_stddev[:,:num_blocks,:,:])
            noise_stddev = ((self.softplus(raw_noise_stddev) + 1e-2))
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits

            raw_noise_stddev_classifier = torch.matmul(hn, self.noise_stddev_for_classifier)
            noise_stddev_classifier = self.softplus(raw_noise_stddev_classifier)
            noisy_logits_classifier = clean_logits_classifier + torch.randn_like(clean_logits_classifier) * noise_stddev_classifier
            logits_classifier = noisy_logits_classifier
        else:
            logits = clean_logits
            logits_classifier = clean_logits_classifier

        topk_vals, topk_indices = logits.topk(self.topk, dim=-1)
        x = torch.ones_like(logits) * float('-inf')
        x.scatter_(-1, topk_indices, topk_vals)


        topk_vals_for_classifier, topk_indices_for_classifier = logits_classifier.topk(self.topk, dim=-1)
        x_for_classifier = torch.ones_like(logits_classifier) * float('-inf')
        x_for_classifier.scatter_(-1, topk_indices_for_classifier, topk_vals_for_classifier)

        expert_weights = F.softmax(x/T, dim=-1) # ["attn.proj", "attn.qkv", "fc1", "fc2"]
        expert_weights_for_classifier = F.softmax(x_for_classifier/T, dim=-1)


        # print(expert_weights.shape)
        # expert_weights = torch.matmul(lstm_out, self.weight)
        

        return expert_weights, expert_weights_for_classifier
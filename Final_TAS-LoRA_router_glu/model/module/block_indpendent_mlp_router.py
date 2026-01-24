import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Router(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_experts, num_blocks, max_bias):
        """
        input_dim: 각 레이어의 파라미터 (qkv-dim, mlp ratio, head num 등)의 차원
        hidden_dim: LSTM의 hidden state 차원
        num_experts: 선택할 expert의 개수
        num_blocks: Supernet의 레이어 개수
        """
        super(Router, self).__init__()
        
        # self.embedding = nn.Embedding(3, embedding_dim)  # 각 레이어의 파라미터를 hidden_dim 차원으로 embedding
        self.embedding_mlp_ratio = nn.Embedding(3, embedding_dim)
        self.embedding_head_num = nn.Embedding(3, embedding_dim)
        self.embedding_embed_dim = nn.Embedding(3, embedding_dim)
        self.embedding_depth = nn.Embedding(3, embedding_dim)

        # self.lstm = nn.LSTM(embedding_dim * 4, hidden_dim, num_layers = 1, batch_first=True, bidirectional = False, bias = False)  # LSTM으로 layer sequence를 처리
        self.block_mlp = nn.Sequential(
            nn.Linear(embedding_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim) # 최종 hidden_dim으로 맞춤
        )
        # self.fc = nn.Linear(hidden_dim, num_experts)  # Expert weight를 출력하기 위한 fully connected layer
        num_modules = 4
        

        self.num_groups  = num_experts
        self.num_modules = 4   # 고정값(=4)라고 하셨으므로 하드코딩
        self.num_blocks  = num_blocks
        self.num_experts = num_experts
        self.hidden_dim  = hidden_dim

        self.weight = nn.Parameter(
            torch.zeros(
                self.num_groups,
                self.num_modules,
                self.num_blocks,
                self.hidden_dim,
                self.num_experts
            )
        )
        self.bias = nn.Parameter(
            torch.zeros(
                self.num_groups,
                self.num_modules,
                self.num_blocks,
                self.num_experts
            )
        )

        self.weight_for_classifier = nn.Parameter(
            torch.zeros(self.num_groups, self.hidden_dim, self.num_experts)
        )
        self.bias_for_classifier = nn.Parameter(
            torch.zeros(self.num_groups, self.num_experts)
        )


        self.init_bias(max_bias)
        # # Xavier initialization
        # nn.init.xavier_normal_(self.weight)
        # nn.init.xavier_normal_(self.weight_for_classifer)

    def init_bias(self, bias_val):
        with torch.no_grad():
            self.bias.zero_()
            for g in range(self.num_groups):
                self.bias[g, :, :, g] = bias_val
                self.bias_for_classifier[g, g] = bias_val

    def build_aggregated_weight_and_bias(
    self, 
    group_info
    ):
        """
        group_info: (num_blocks, num_modules)
        - group_info[i, j] = g  (해당 블록 i, 모듈 j의 그룹ID)
        
        self.weight.shape = (num_groups, num_modules, num_blocks, hidden_dim, num_experts)
        self.bias.shape   = (num_groups, num_modules, num_blocks, num_experts)
        
        return:
        aggregated_weight: (num_modules, num_blocks, hidden_dim, num_experts)
        aggregated_bias:   (num_modules, num_blocks, num_experts)
        """
        device = self.weight.device
        dtype  = self.weight.dtype
        
        # 최종적으로 모듈, 블록 축 순서로 모아서 쓸 것이므로
        aggregated_weight = torch.zeros(
            self.num_modules,
            self.num_blocks,
            self.hidden_dim,
            self.num_experts,
            device=device,
            dtype=dtype
        )
        aggregated_bias = torch.zeros(
            self.num_modules,
            self.num_blocks,
            self.num_experts,
            device=device,
            dtype=dtype
        )
        
        # 이중 for문으로 (i=block, j=module)
        # group g = group_info[i, j]
        # => self.weight[g, j, i], self.bias[g, j, i]를 복사
        num_blocks = group_info.shape[0]
        for i in range(num_blocks):
            for j in range(self.num_modules):
                g = group_info[i, j].item()
                
                # self.weight[g, j, i]: shape (hidden_dim, num_experts)
                aggregated_weight[j, i] = self.weight[g, j, i]
                
                # self.bias[g, j, i]: shape (num_experts,)
                aggregated_bias[j, i]  = self.bias[g, j, i]
                
        return aggregated_weight, aggregated_bias



    def forward_normal(self, layer_inputs, T, group_info):
        """
        layer_inputs: 각 레이어의 파라미터 정보, shape: (batch_size, num_layers, input_dim)
        """
        num_blocks = layer_inputs.shape[1]
        batch_size = layer_inputs.shape[0]

        embed_mlp_ratio = self.embedding_mlp_ratio(layer_inputs[..., 0])
        embed_head_num = self.embedding_head_num(layer_inputs[..., 1])
        embed_embed_dim = self.embedding_embed_dim(layer_inputs[..., 2])
        embed_depth = self.embedding_depth(layer_inputs[..., 3])
        embed = torch.cat([embed_mlp_ratio, embed_head_num, embed_embed_dim, embed_depth], dim=-1)

        embed = embed.view(1, num_blocks, -1)
        # print(embed.shape)
        # LSTM으로 layer sequence를 처리
        mlp_out = self.block_mlp(embed)
        # print(lstm_out.shape)
        
        
        # 각 레이어마다 expert weight를 계산
        # expert_weights = self.fc(lstm_out)  # shape: (batch_size, num_layers, num_experts)
        aggW, aggB = self.build_aggregated_weight_and_bias(group_info)
        expert_weights = torch.einsum('bsh,mshn->bmsn', mlp_out, aggW[:,:num_blocks,:,:]) + aggB[:,:num_blocks,:].unsqueeze(0)
        # shape: (batch_size, num_modules, num_layers, num_experts)

        expert_weights = torch.softmax(expert_weights / T, dim=-1) # ["attn.proj", "attn.qkv", "fc1", "fc2"]

        combined_features = mlp_out.mean(dim=1, keepdim=True) # (batch, 1, hidden_dim)
        classifier_group = group_info[-1,-1]
        weight_for_classifier = self.weight_for_classifier[classifier_group, :, :].unsqueeze(0)
        bias_for_classifier = self.bias_for_classifier[classifier_group, :].unsqueeze(0)

        expert_weights_for_classifier = torch.matmul(combined_features, weight_for_classifier) + bias_for_classifier # shape: (batch_size, num_layers, num_experts)
        expert_weights_for_classifier = torch.softmax(expert_weights_for_classifier/T, dim=-1) 
        
        

        # print(expert_weights.shape)
        # expert_weights = torch.matmul(lstm_out, self.weight)
        

        return expert_weights, expert_weights_for_classifier
    
    def forward(self, layer_inputs, T, group_info, warmup=False):
        return self.forward_normal(layer_inputs, T, group_info)
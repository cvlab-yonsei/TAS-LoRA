import torch
import torch.nn as nn


class Router(nn.Module):
    """Architecture-aware router that generates expert blending weights.

    Given the architecture specification of a sampled sub-network (mlp ratio,
    head count, embed dim, depth), the router produces per-module, per-block
    expert weights via an LSTM followed by learnable group-specific projections.

    Args:
        embedding_dim: Dimension of architecture choice embeddings.
        hidden_dim: LSTM hidden state dimension.
        num_experts: Number of LoRA experts.
        num_blocks: Maximum number of transformer blocks in the supernet.
        max_bias: Initial bias value for group-specific expert selection.
    """

    NUM_MODULES = 4  # attn.proj, attn.qkv, fc1, fc2

    def __init__(self, embedding_dim, hidden_dim, num_experts, num_blocks, max_bias):
        super().__init__()

        self.embedding_mlp_ratio = nn.Embedding(3, embedding_dim)
        self.embedding_head_num = nn.Embedding(3, embedding_dim)
        self.embedding_embed_dim = nn.Embedding(3, embedding_dim)
        self.embedding_depth = nn.Embedding(3, embedding_dim)

        self.lstm = nn.LSTM(
            embedding_dim * 4, hidden_dim,
            num_layers=1, batch_first=True, bidirectional=False, bias=False)

        self.num_groups = num_experts
        self.num_blocks = num_blocks
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim

        self.weight = nn.Parameter(torch.zeros(
            self.num_groups, self.NUM_MODULES, self.num_blocks,
            self.hidden_dim, self.num_experts))
        self.bias = nn.Parameter(torch.zeros(
            self.num_groups, self.NUM_MODULES, self.num_blocks,
            self.num_experts))

        self.weight_for_classifier = nn.Parameter(
            torch.zeros(self.num_groups, self.hidden_dim, self.num_experts))
        self.bias_for_classifier = nn.Parameter(
            torch.zeros(self.num_groups, self.num_experts))

        self.init_bias(max_bias)

    def init_bias(self, bias_val):
        """Initialize bias so that each group favours its own expert index."""
        with torch.no_grad():
            self.bias.zero_()
            for g in range(self.num_groups):
                self.bias[g, :, :, g] = bias_val
                self.bias_for_classifier[g, g] = bias_val

    def build_aggregated_weight_and_bias(self, group_info):
        """Select group-specific weights/biases for each (block, module).

        Args:
            group_info: LongTensor of shape (num_blocks, num_modules) where
                each entry is a group ID.

        Returns:
            aggregated_weight: (num_modules, num_blocks, hidden_dim, num_experts)
            aggregated_bias:   (num_modules, num_blocks, num_experts)
        """
        num_blocks = group_info.shape[0]

        # Use advanced indexing instead of double loop for efficiency
        block_idx = torch.arange(num_blocks, device=group_info.device)
        module_idx = torch.arange(self.NUM_MODULES, device=group_info.device)
        bi, mi = torch.meshgrid(block_idx, module_idx, indexing='ij')
        gi = group_info  # (num_blocks, num_modules)

        # self.weight[g, m, b] -> aggregated_weight[m, b]
        aggregated_weight = self.weight[gi, mi, bi]  # (num_blocks, num_modules, hidden_dim, num_experts)
        aggregated_weight = aggregated_weight.permute(1, 0, 2, 3)  # (num_modules, num_blocks, ...)

        aggregated_bias = self.bias[gi, mi, bi]  # (num_blocks, num_modules, num_experts)
        aggregated_bias = aggregated_bias.permute(1, 0, 2)  # (num_modules, num_blocks, num_experts)

        return aggregated_weight, aggregated_bias

    def forward(self, layer_inputs, T, group_info, warmup=False):
        """Compute expert blending weights for a given architecture.

        Args:
            layer_inputs: Architecture indices, shape (1, num_blocks, 4).
                          Channels: [mlp_ratio_idx, head_num_idx, embed_dim_idx, depth_idx].
            T: Temperature for softmax.
            group_info: Group assignment tensor (num_blocks, num_modules).
            warmup: Unused, kept for API compatibility.

        Returns:
            expert_weights: (1, num_modules, num_blocks, num_experts)
            expert_weights_for_classifier: (1, 1, num_experts)
        """
        num_blocks = layer_inputs.shape[1]

        # Embed each architecture choice and concatenate
        embed = torch.cat([
            self.embedding_mlp_ratio(layer_inputs[..., 0]),
            self.embedding_head_num(layer_inputs[..., 1]),
            self.embedding_embed_dim(layer_inputs[..., 2]),
            self.embedding_depth(layer_inputs[..., 3]),
        ], dim=-1)

        embed = embed.view(1, num_blocks, -1)
        lstm_out, (hn, cn) = self.lstm(embed)

        # Compute per-module, per-block expert logits via group-specific projection
        aggW, aggB = self.build_aggregated_weight_and_bias(group_info)
        expert_logits = (
            torch.einsum('bsh,mshn->bmsn', lstm_out, aggW[:, :num_blocks, :, :])
            + aggB[:, :num_blocks, :].unsqueeze(0))
        expert_weights = torch.softmax(expert_logits / T, dim=-1)

        # Classifier expert weights (uses last hidden state)
        classifier_group = group_info[-1, -1]
        w_cls = self.weight_for_classifier[classifier_group].unsqueeze(0)
        b_cls = self.bias_for_classifier[classifier_group].unsqueeze(0)
        expert_weights_cls = torch.softmax(
            (torch.matmul(hn, w_cls) + b_cls) / T, dim=-1)

        return expert_weights, expert_weights_cls

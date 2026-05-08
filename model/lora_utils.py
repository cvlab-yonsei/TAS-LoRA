import torch.nn as nn
from model.module.multihead_super import AttentionSuper
from model.module.Linear_super import LinearSuper
from model.module.qkv_super import qkv_super
from model.supernet_transformer import TransformerEncoderLayer
from model.module.MoeLORA_layer_for_linear import MixtureOfLoRA_for_linear
from model.module.MoeLORA_layer_for_qkv import MixtureOfLoRA_for_qkv


def replace_with_lora(model, rank, has_ddp_wrapper=False):
    """Replace linear layers with MoE-LoRA layers in the model.

    Args:
        model: The supernet model (may be wrapped with DDP).
        rank: List of LoRA ranks, one per expert. e.g. [8]*12
        has_ddp_wrapper: If True, the model head is at model.module.head.
    """
    for name, m in model.named_modules():
        if isinstance(m, AttentionSuper):
            if hasattr(m, 'qkv') and isinstance(m.qkv, LinearSuper):
                m.qkv = MixtureOfLoRA_for_linear(m.qkv, rank)
            elif hasattr(m, 'qkv') and isinstance(m.qkv, qkv_super):
                m.qkv = MixtureOfLoRA_for_qkv(m.qkv, rank)

            if hasattr(m, 'proj'):
                m.proj = MixtureOfLoRA_for_linear(m.proj, rank)

        if isinstance(m, TransformerEncoderLayer):
            if hasattr(m, 'fc1') and isinstance(m.fc1, LinearSuper):
                m.fc1 = MixtureOfLoRA_for_linear(m.fc1, rank)
            if hasattr(m, 'fc2') and isinstance(m.fc2, LinearSuper):
                m.fc2 = MixtureOfLoRA_for_linear(m.fc2, rank)

    if has_ddp_wrapper:
        model.module.head = MixtureOfLoRA_for_linear(model.module.head, rank)
    else:
        model.head = MixtureOfLoRA_for_linear(model.head, rank)


def decode_cand_tuple(cand_tuple):
    """Decode a candidate architecture tuple into components.

    Returns:
        depth, mlp_ratio_list, num_heads_list, embed_dim
    """
    depth = cand_tuple[0]
    return depth, list(cand_tuple[1:depth+1]), list(cand_tuple[depth+1:2*depth+1]), cand_tuple[-1]

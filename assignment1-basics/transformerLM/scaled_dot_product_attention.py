import math
import torch
from transformerLM.softmax import softmax

def scaled_dot_product_attention(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, mask: torch.Tensor | None = None):
    """
    Note: ... represents any number of other batch-like dimensions, if provided.

    :param queries: tensor of shape (batch_size, ..., q_seq_len, d_k)
    :param keys: tensor of shape (batch_size, ..., k_seq_len, d_k)
    :param values: tensor of shape (batch_size, ..., k_seq_len, d_v)
    :param mask: (optional) user-provided boolean mask of shape (q_seq_len, k_seq_len)

    :return: out: tensor of shape (batch_size, ..., q_seq_len, d_v)
    """
    # print(queries.shape)
    # print(keys.shape)
    # print(values.shape)
    d_k = queries.shape[-1]

    attn_logits = torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(d_k)
    # attn_logits.shape: (batch_size, ..., q_seq_len, k_seq_len)
    if mask is not None:
        attn_logits = attn_logits.masked_fill(~mask, -math.inf)

    attn_probs = softmax(attn_logits, dim_to_apply=-1)
    # print(attn_probs.shape)

    out = torch.matmul(attn_probs, values)
    # print(out.shape)
    return out


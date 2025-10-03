import torch
import torch.nn as nn
from transformerLM.multihead_self_attention import MultiheadSelfAttention
from transformerLM.positionwise_feedforward import SwiGLU
from transformerLM.linear_and_embedding import Linear, Embedding
from transformerLM.rmsnorm import RMSNorm

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope_theta: float, max_seq_len: int):
        """
        :param d_model: Dimensionality of the Transformer block inputs
        :param num_heads: Number of heads to use in multi-head self-attention
        :param d_ff: Dimensionality of the position-wise feed-forward inner layer
        :param rope_theta, max_seq_len: MSA parameter
        """
        super().__init__()

        self.attn = MultiheadSelfAttention(d_model, num_heads, rope_theta, max_seq_len)
        self.ln1 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.ln2 = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: (batch_size, seq_len, d_model)
        :return: (batch_size, seq_len, d_model)
        """
        # first sub-block: y = x + MHSA(RMSNorm(x))
        y = x + self.attn(self.ln1(x))
        # second sub-block: out = y + PWFF(RMSNorm(y))
        out = y + self.ffn(self.ln2(y))

        return out



class TransformerLM(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope_theta: float, vocab_size: int, context_length: int, num_layers: int):
        """Accept all the aforementioned construction parameters for the Transformer block, as well as these additional parameters:
        :param vocab_size: the size of the vocabulary, necessary for determining the dimensionality of the token embedding matrix;
        :param context_length: the maximum context length, necessary for determining the dimensionality of the position embedding matrix;
        :param num_layers: the number of Transformer blocks to use"""
        super().__init__()
        self.token_embeddings = Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, rope_theta, context_length) for _ in range(num_layers)])
        self.ln_final = RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        :param tokens: (batch_size, tokens)
        :return:
        """
        x = self.token_embeddings(tokens) # (batch_size, tokens, d_model)
        for layer in self.layers:
            x = layer(x)

        x = self.ln_final(x)
        out = self.lm_head(x)
        return out

def accounting_trainable_params(vocab_size, context_length, num_layers, d_model, num_heads, d_ff):
    trainable_params = {}

    # token_embeddings: (vocab_size, d_model)
    trainable_params['token_embeddings'] = vocab_size * d_model

    # single transformer block: attn, ln1, ffn, ln2
    # attn: W_q, W_k, W_v, W_out, each d_model * d_model
    # ln1: d_model; ln2: d_model
    # ffn: W1, W2, W3, each d_model * d_ff
    # all these above, multiplied by num_layers
    trainable_params['transformer_attn'] = (4 * d_model * d_model) * num_layers
    trainable_params['transformer_ff'] = (4 * d_model * d_ff) * num_layers
    trainable_params['transformer_rmsnorm'] = (2 * d_model) * num_layers

    # ln_final: RMSNorm(d_model): d_model
    trainable_params['ln_final'] = d_model
    # lm_head: d_model * vocab_size
    trainable_params['lm_head'] = d_model * vocab_size

    total_trainable_params = 0
    for k, v in trainable_params.items():
        total_trainable_params += v

    return total_trainable_params

def accounting_flops(vocab_size, context_length, num_layers, d_model, num_heads, d_ff):
    """
    Assume a single input sequence (batch dim = 1) with context_length tokens. Only consider matrix multiplications
    """

    flops_dict = {}
    # token embeddings: lookup, not matmul
    #
    # single layer: repeat num_layer times
    # - attn (Q, K, V, scaled_dot_product_attn, out)
    # self.q_proj(x): (tokens, d_model) @ (d_model, d_model) -> 2 * tokens * d_model ** 3
    # self.k_proj(x): (tokens, d_model) @ (d_model, d_model) -> 2 * tokens * d_model ** 3
    # self.v_proj(x): (tokens, d_model) @ (d_model, d_model) -> 2 * tokens * d_model ** 3
    # scaled_dot_product_attn -> out:
    #       - Queries * Keys.T: (d_model, d_model) @ (d_model, d_model) -> 2 * d_model ** 4
    #       - attn_probs * Values: (d_model, d_model) @ (d_model, d_model) -> 2 * d_model ** 4
    # self.out_proj(out): (d_model, d_model) @ (d_model, tokens) -> 2 * tokens * d_model ** 3
    # - ffn
    # def forward(self, x: torch.Tensor) -> torch.Tensor:
    #         """FFN(x) = SwiGLU(x, w1, w2, w3) = w2(SiLU(w1x) * w3x)"""
    #         x_w1 = x @ self.w1.weight.T # (tokens, d_model) @ (d_model, d_ff) -> 2 * tokens * d_model ** 2 * d_ff
    #         silu_x_w1 = x_w1 * torch.sigmoid(x_w1)
    #
    #         x_w3 = x @ self.w3.weight.T # (tokens, d_model) @ (d_model, d_ff) -> 2 * tokens * d_model ** 2 * d_ff
    #
    #         return (silu_x_w1 * x_w3) @ self.w2.weight.T # (tokens, d_ff) @ (d_ff, d_model) -> 2 * tokens * d_ff ** 2 * d_model
    #
    # lm_head: (tokens, d_model) @ (d_model, vocab_size) -> 2 * tokens * d_model ** 2 * vocab_size

    flops_dict['transformer_attn'] = (3 * (2 * context_length * d_model ** 3) + 2 * (2 * d_model ** 4) + 2 * context_length * d_model ** 3) * num_layers
    flops_dict['transformer_ffn'] = (2 * (2 * context_length * d_model ** 2 * d_ff) + 2 * context_length * d_ff ** 2 * d_model) * num_layers
    flops_dict['lm_head'] = 2 * context_length * d_model ** 2 * vocab_size

    return flops_dict

def convert_values_into_proportions(d):
    denominator = sum(d.values())
    new_d = {}
    for k, v in d.items():
        new_d[k] = v / denominator
    return new_d





if __name__ == '__main__':
    # num_params = accounting_trainable_params(vocab_size=50257, context_length=1024, num_layers=48, d_model=1600, num_heads=25, d_ff=6400)
    # print(num_params)
    # print(num_params * 4 / 1024 ** 3)

    flops_dict = accounting_flops(vocab_size=50257, context_length=1024, num_layers=48, d_model=1600, num_heads=25, d_ff=6400)

    print(flops_dict)
    print(convert_values_into_proportions(flops_dict))
    print()
    # print(max(flops_dict.values()))
    # print(sum(flops_dict.values()))


    # flops_small = accounting_flops(vocab_size=50257, context_length=1024, num_layers=12, d_model=768, num_heads=12, d_ff=6400)
    # flops_small_in_proportions = convert_values_into_proportions(flops_small)
    #
    # flops_medium = accounting_flops(vocab_size=50257, context_length=1024, num_layers=24, d_model=1024, num_heads=16, d_ff=6400)
    # flops_medium_in_proportions = convert_values_into_proportions(flops_medium)
    #
    # flops_large = accounting_flops(vocab_size=50257, context_length=1024, num_layers=36, d_model=1280, num_heads=20, d_ff=6400)
    # flops_large_in_proportions = convert_values_into_proportions(flops_large)
    #
    # print(f"small: {flops_small}")
    # print(f"small in props: {flops_small_in_proportions}")
    # print()
    # print(f"medium: {flops_medium}")
    # print(f"medium in props: {flops_medium_in_proportions}")
    # print()
    # print(f"large: {flops_large}")
    # print(f"large in props: {flops_large_in_proportions}")


    flops_long_context = accounting_flops(vocab_size=50257, context_length=16384, num_layers=48, d_model=1600, num_heads=25, d_ff=6400)
    print(sum(flops_long_context.values()))
    print(convert_values_into_proportions(flops_long_context))






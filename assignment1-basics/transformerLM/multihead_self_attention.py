import math
import torch
import torch.nn as nn
from einops import rearrange
from transformerLM.scaled_dot_product_attention import scaled_dot_product_attention
from transformerLM.RoPE import RotaryPositionalEmbedding
from transformerLM.linear_and_embedding import Linear

class MultiheadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope_theta: float | None = None, max_seq_len: int | None = None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads

        # d_head
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        # linear layers for q, k and v
        self.q_proj = Linear(d_model, d_model)
        nn.init.trunc_normal_(self.q_proj.weight, mean=0, std=math.sqrt(2 / (d_model + d_model)))
        self.k_proj = Linear(d_model, d_model)
        nn.init.trunc_normal_(self.k_proj.weight, mean=0, std=math.sqrt(2 / (d_model + d_model)))
        self.v_proj = Linear(d_model, d_model)
        nn.init.trunc_normal_(self.v_proj.weight, mean=0, std=math.sqrt(2 / (d_model + d_model)))

        # output layer
        self.output_proj = Linear(d_model, d_model)
        nn.init.trunc_normal_(self.output_proj.weight, mean=0, std=math.sqrt(2 / (d_model + d_model)))

        # causal mask
        self.register_buffer("causal_mask", None, persistent=False)

        if rope_theta and max_seq_len: # if applying RoPE
            self.rope = RotaryPositionalEmbedding(rope_theta, self.d_k, max_seq_len)
            self.apply_rope = True
        else:
            self.apply_rope = False


    def _generate_causal_mask(self, seq_len: int, device):
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: (batch, seq, d_model)
        :return:
        """
        batch_size, seq_len, _ = x.shape

        Q, K, V = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # reshape for multi-head: (batch, seq, d_model) -> (batch, seq, head, d_head) -> (batch, head, seq, d_head)
        Q = rearrange(Q, 'batch seq (head d_head) -> batch head seq d_head', head=self.num_heads)
        K = rearrange(K, 'batch seq (head d_head) -> batch head seq d_head', head=self.num_heads)
        V = rearrange(V, 'batch seq (head d_head) -> batch head seq d_head', head=self.num_heads)

        if self.apply_rope:
            token_positions = torch.arange(seq_len, device=x.device)
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        mask = self._generate_causal_mask(seq_len, device=x.device)

        out = scaled_dot_product_attention(Q, K, V, mask=mask)
        # out shape: (batch_size, head, seq_len, d_head) -> concat heads, get (batch_size, seq_len, d_model)
        out = rearrange(out, 'batch_size head seq_len d_head -> batch_size seq_len (head d_head)')

        # final layer
        out = self.output_proj(out)
        return out





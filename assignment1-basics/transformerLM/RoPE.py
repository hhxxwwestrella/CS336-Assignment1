import torch
import torch.nn as nn
from einops import repeat, rearrange

def build_rope_cache(theta_base, d_k, max_seq_len):
    half_dim = d_k // 2
    token_indices_as_row = torch.arange(max_seq_len)
    inv_freqs_as_col = 1 / (theta_base ** (torch.arange(0, half_dim) / half_dim))
    # freqs_table: row * col
    freqs_table = torch.einsum("i, j -> ij", token_indices_as_row, inv_freqs_as_col)

    freqs_table_repeated_for_pairs = repeat(freqs_table, "n m -> n (m r)", r=2)

    return freqs_table_repeated_for_pairs.cos(),freqs_table_repeated_for_pairs.sin()

def apply_rope(x, cos, sin):
    """x:   [batch, seq_len, d]
    cos: [seq_len, d]
    sin: [seq_len, d]"""
    x_split_d = rearrange(x, "... n (m r) -> ... n m r", r=2)
    cos_split_d = rearrange(cos, "... n (m r) -> 1 ... n m r", r=2)
    sin_split_d = rearrange(sin, "... n (m r) -> 1 ... n m r", r=2)

    x1, x2 = x_split_d[..., 0], x_split_d[..., 1]
    x1_rot = x1 * cos_split_d[..., 0] - x2 * sin_split_d[..., 0]
    x2_rot = x1 * sin_split_d[..., 1] + x2 * cos_split_d[..., 1]
    out = rearrange(torch.stack([x1_rot, x2_rot], dim=0), 'r b ... n m -> b ... n (m r)')
    return out


class RotaryPositionalEmbedding(nn.Module):
    """Apply RoPE to the input tensor"""
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        """Construct the RoPE module and create buffers if needed
        :param theta: RoPE parameter
        :param d_k: Dimensionality of query and key vectors
        :param max_seq_len: Maximum sequence length that will be input
        :param device: Device to store the buffer on"""
        super().__init__()
        cos, sin = build_rope_cache(theta, d_k, max_seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        if device:
            self.device = device

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape.
        * Tolerate x with an arbitrary number of batch dimensions.
        * Assume that the token positions are a tensor of shape (..., seq_len) specifying the token positions of x along the sequence dimension.
        * Use the token positions to slice your (possibly precomputed) cos and sin tensors along the sequence dimension."""
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]

        return apply_rope(x, cos, sin)

if __name__ == '__main__':
    torch.manual_seed(0)
    x   = torch.randn(1, 12, 32)
    cos = torch.randn(12, 32)
    sin = torch.randn(12, 32)

    y = apply_rope(x, cos, sin)
    print(y.shape)
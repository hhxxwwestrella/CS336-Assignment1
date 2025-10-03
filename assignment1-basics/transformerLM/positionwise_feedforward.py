import math
import torch
import torch.nn as nn
from transformerLM.linear_and_embedding import Linear
def round_to_multiple(num, base=64):
    return int(base * round(num / base))

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        if not d_ff:
            self.d_ff = round_to_multiple((8/3) * d_model)
        else:
            self.d_ff = d_ff

        # w1 = nn.Parameter((torch.Tensor(self.d_ff, self.d_model)))
        w1 = Linear(self.d_model, self.d_ff)
        nn.init.trunc_normal_(w1.weight, mean=0, std=math.sqrt(2 / (self.d_model + self.d_ff)))

        # w2 = nn.Parameter((torch.Tensor(self.d_model, self.d_ff)))
        w2 = Linear(self.d_ff, self.d_model)
        nn.init.trunc_normal_(w2.weight, mean=0, std=math.sqrt(2 / (self.d_ff + self.d_model)))

        # w3 = nn.Parameter((torch.Tensor(self.d_ff, self.d_model)))
        w3 = Linear(self.d_model, self.d_ff)
        nn.init.trunc_normal_(w3.weight, mean=0, std=math.sqrt(2 / (self.d_model + self.d_ff)))

        if device:
            w1, w2, w3 = w1.to(device), w2.to(device), w3.to(device)

        if dtype:
            w1, w2, w3 = w1.to(dtype), w2.to(dtype), w3.to(dtype)

        self.device, self.dtype = device, dtype
        self.w1, self.w2, self.w3 = w1, w2, w3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """FFN(x) = SwiGLU(x, w1, w2, w3) = w2(SiLU(w1x) * w3x)"""
        x_w1 = x @ self.w1.weight.T
        silu_x_w1 = x_w1 * torch.sigmoid(x_w1)

        x_w3 = x @ self.w3.weight.T

        return (silu_x_w1 * x_w3) @ self.w2.weight.T

import math
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None =None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        weight = nn.Parameter(torch.ones(d_model)) # gain parameters
        if device:
            weight = weight.to(device)
        if dtype:
            weight = weight.to(dtype)

        self.weight = weight
        self.device = device
        self.dtype = dtype


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process an input tensor of shape (batch_size, sequence_length, d_model) and return a tensor of the same shape. Upcast the input to torch.float32 to prevent overflow when squaring the input. Later, downcast to the original dtype."""
        in_dtype = x.dtype
        x = x.to(torch.float32)
        if self.device:
            x = x.to(self.device)

        sum_x_squared = torch.square(x).sum(dim=2, keepdim=True)
        denominator = torch.sqrt((1/self.d_model) * sum_x_squared + self.eps)

        x_rmsnormed = (x * self.weight) / denominator

        return x_rmsnormed.to(in_dtype)

if __name__ == '__main__':
    my_rmsnorm = RMSNorm(d_model=10, eps=1e-5)
    torch.manual_seed(0)
    print(my_rmsnorm.forward(torch.randn(2, 3, 10)))





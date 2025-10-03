import torch

def softmax(x: torch.Tensor, dim_to_apply: int) -> torch.Tensor:
    """
    :param x: the input tensor
    :param dim_to_apply: apply softmax to the i-th dimension of the input tensor x
    :return: out: the output tensor having the same shape as the input tensor x, but its i-th dimension will now have a normalized probability distribution.

    Note: use the trick of subtracting the maximum value in the i-th dimension from all elements of the i-th dimension to avoid numerical stability issues.
    """
    maximum_in_ith, _ = x.max(dim=dim_to_apply, keepdim=True)
    x_exp = torch.exp(x - maximum_in_ith)

    denominator = torch.sum(x_exp, dim=dim_to_apply, keepdim=True)
    return x_exp / denominator
import math
import torch
import torch.nn as nn

class Linear(torch.nn.Module):
    """Follow the interface of PyTorch's built-in nn.linear module, except for not having a bias argument or parameter"""
    def __init__(self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        """
        :param in_features: final dimension of the input
        :param out_features: final dimension of the output
        :param device: device to store the parameters on
        :param dtype: data type of the parameters
        """
        super().__init__()

        weight = nn.Parameter(torch.Tensor(out_features, in_features))
        nn.init.trunc_normal_(weight, mean=0, std=math.sqrt(2/(in_features+out_features)))

        if device:
            weight = weight.to(device)
        if dtype:
            weight = nn.Parameter(weight.to(dtype))

        self.weight = weight
        self.device = device
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the linear transformation to the input"""
        if self.device:
            x = x.to(self.device)
        out = x @ self.weight.T
        return out


class Embedding(torch.nn.Module):
    """Perform an embedding lookup following the interface of PyTorch's built-in nn.Embedding module."""
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        """
        :param num_embeddings: Size of the vocabulary
        :param embedding_dim: Dimension of the embedding vectors, i.e., d_model
        :param device: Device to store the parameters on
        :param dtype: Data type of the parameters
        """
        super().__init__()

        embedding_mat = torch.nn.Parameter(torch.Tensor(num_embeddings, embedding_dim))
        nn.init.trunc_normal_(embedding_mat, mean=0, std=1)

        if device:
            embedding_mat = embedding_mat.to(device)
        if dtype:
            embedding_mat = embedding_mat.to(dtype)

        self.weight = embedding_mat
        self.device = device
        self.dtype = dtype

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Lookup the embedding vectors for the given token IDs."""
        if self.device:
            token_ids = token_ids.to(self.device)
        embedding_vecs = self.weight[token_ids]
        return embedding_vecs










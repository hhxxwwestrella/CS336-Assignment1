import torch
import numpy as np
import random

def data_loading(x: np.array, batch_size: int, context_length: int, device: str) -> tuple:
    """
    :param x: a single numpy array with integer token IDs: x = (x_1, ..., x_n)
    :param batch_size, context_length: each batch consists of B sequences of length m, paired with the corresponding next tokens, also with length m
    :param device: 'cpu' or 'cuda:0' or 'mps'
    :return: sample_and_target: the sampled input sequences and the corresponding next-token targets, both having shape (batch_size, context_length) containing token IDs and both placed on the requested device

    Sampling: any 1 <= i < n-m gives a valid training sequence.
    """
    n = len(x)

    sampled_starts = random.sample(range(0, n-context_length), batch_size)
    sampled_input_seqs = []
    sampled_target_seqs = []
    for start in sampled_starts:
        sampled_input_seqs.append(torch.tensor(x[start:start+context_length]))
        sampled_target_seqs.append(torch.tensor(x[start+1:start+context_length+1]))

    sampled_input_seqs = torch.stack(sampled_input_seqs, dim=0)
    sampled_target_seqs = torch.stack(sampled_target_seqs, dim=0)
    assert sampled_input_seqs.shape == (batch_size, context_length) and sampled_target_seqs.shape == (batch_size, context_length)

    sampled_input_seqs = sampled_input_seqs.to(device)
    sampled_target_seqs = sampled_target_seqs.to(device)

    return sampled_input_seqs, sampled_target_seqs
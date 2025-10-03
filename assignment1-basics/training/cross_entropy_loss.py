import torch
from einops import rearrange

def cross_entropy(predicted_logits, targets):
    """
    Compute cross entropy -log(softmax(o_i)[x_{i+1}]), handling the following:
    - Subtract the largest element for numerical stability
    - Cancel out log and exp whenever possible （log-sum-exp trick)
    - Handle any additional batch dimensions and return the average across the batch. We assume batch-like dimensions always come first, before the vocabulary size dimension
    :param predicted_logits: batch, ..., vocab_size
    :param targets: batch, ...
    :return:
    """
    logsumexp = torch.logsumexp(predicted_logits, dim=-1)

    target_logits = predicted_logits.gather(
        dim = -1,
        index = rearrange(targets, "batch ... -> batch ... 1")
    )
    target_logits = rearrange(target_logits, "batch ... 1 -> batch ...")

    neg_log_likelihood = -(target_logits - logsumexp)

    return neg_log_likelihood.mean(dim=0) # return the average across the batch
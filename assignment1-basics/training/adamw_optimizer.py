import torch
import math
from collections.abc import Callable, Iterable
from collections import defaultdict
from typing import Optional

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay = 0.01, betas=(0.9, 0.999), eps=1e-8):
        defaults = dict(alpha=lr, weight_decay=weight_decay, betas=betas, eps=eps)
        super().__init__(params, defaults)
        first_moment_groups, second_moment_groups = [], []
        for group in self.param_groups:
            group_first_moment_dict, group_second_moment_dict = defaultdict(list), defaultdict(list)
            for param in group['params']:
                group_first_moment_dict['params'].append(torch.zeros_like(param))
                group_second_moment_dict['params'].append(torch.zeros_like(param))
            first_moment_groups.append(group_first_moment_dict)
            second_moment_groups.append(group_second_moment_dict)

        self.first_moment_groups = first_moment_groups
        self.second_moment_groups = second_moment_groups



    def step(self, closure: Optional[Callable]=None):
        """
        Make one update of the parameters. Iterate through each parameter tensor p and modify them in place, i.e., setting p.data, which holds the tensor associated with that parameter based on the gradient p.grad (if it exists), the tensor representing the gradient of the loss with respect to that parameter.
        """
        loss = None if closure is None else closure()
        for group_idx, group in enumerate(self.param_groups):
            for param_idx, param in enumerate(group["params"]):
                if param.grad is None:
                    continue

                state = self.state[param] # Get state associated with p.
                t = state.get("t", 1) # Get iteration number from the state, or initial value starting at 1

                grad = param.grad.data # Get the gradient of loss w.r.t. p

                # Update the first moment estimate
                beta1 = self.defaults["betas"][0]
                m = self.first_moment_groups[group_idx]["params"][param_idx]
                updated_m = m * beta1 + (1 - beta1) * grad
                self.first_moment_groups[group_idx]["params"][param_idx] = updated_m

                # Update the second moment estimate
                beta2 = self.defaults["betas"][1]
                v = self.second_moment_groups[group_idx]["params"][param_idx]
                updated_v = v * beta2 + (1 - beta2) * grad**2
                self.second_moment_groups[group_idx]["params"][param_idx] = updated_v

                # Compute adjusted alpha for iteration t
                alpha_t = self.defaults["alpha"] * (math.sqrt(1 - beta2**t) / (1 - beta1**t))

                # Update the parameters
                param.data -= alpha_t * (updated_m / (torch.sqrt(updated_v) + self.defaults["eps"]))

                # Apply weight decay
                param.data *= (1 - self.defaults["alpha"] * self.defaults["weight_decay"])

                state["t"] = t + 1 # Increment iteration number


        return loss

class AdamWAccounting:
    """Compute how much memory and compute running AdamW requires, assuming we are using float32 for every tensor."""
    def __init__(self, batch_size, vocab_size, context_length, num_layers, d_model, num_heads):
        self.batch_size = batch_size
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.d_model = d_model
        self.d_ff = d_model * 4 # Assuming this
        self.num_heads = num_heads

    def peak_memory(self):
        """
        Decompose the answer based on the memory usage of the parameters, activations, gradients and optimizer state.

        For simplicity, when calculating memory usage of activations, consider only the following components:
        * Transformer block
            - RMSNorm(s)
            - Multi-head self-attention sublayer: QKV projections, Q.T @ K matrix multiply, softmax, weighted sum of values, output projection.
        * final RMSNorm
        * output embedding
        * cross-entropy on logits

        :return: memory_accounting_dict
        """
        memory_accounting_dict = {}
        # TODO: consider one sample first
        # Parameters: see transformerLM.transformer.accounting_trainable_params
        parameters_accounting = {'token_embeddings': self.vocab_size * self.d_model,
                                 'transformer_attn': (4 * self.d_model * self.d_model) * self.num_layers,
                                 'transformer_ff': (4 * self.d_model * self.d_ff) * self.num_layers,
                                 'transformer_rmsnorm': (2 * self.d_model) * self.num_layers,
                                 'ln_final': self.d_model,
                                 'lm_head': self.d_model * self.vocab_size}

        activations = {
            'Transformer_block': {
                'RMSNorms': self.context_length * self.d_model * 2,
                'QKV_projections': self.d_model * self.d_model * 3, # each: (seq_len, d_model) -> (d_model, d_model)
                'Q.T @ K': self.context_length * self.context_length, # (seq_len, d_model) @ (d_model, seq_len) -> (seq_len, seq_len)
                'softmax': self.context_length * self.context_length,
                'weighted sum of values': self.context_length * self.d_model,
                'output projection': self.context_length * self.d_model
            },

            'final RMSNorm': self.context_length * self.d_model,

            'output_embedding': self.context_length * self.vocab_size,

            'cross-entropy on logits': ...

        }

        pass


if __name__ == '__main__':
    pass











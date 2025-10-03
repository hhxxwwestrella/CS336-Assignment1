import torch
from collections.abc import Callable, Iterable
from typing import Optional

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        """
        Initializa the optimizer
        :param params: a collection of parameters to be optimized (or parameter groups, in case the user wants to use different hyperparameters, such as learning rates, for different parts of the model)
        """
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        """
        Make one update of the parameters. Iterate through each parameter tensor p and modify them in place, i.e., setting p.data, which holds the tensor associated with that parameter based on the gradient p.grad (if it exists), the tensor representing the gradient of the loss with respect to that parameter.
        """
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or initial value
                grad = p.grad.data # Get the gradient of loss w.r.t. p

                p.data -= lr * grad # Update weight tensor in-place
                state["t"] = t + 1 # Increment iteration number

        return loss


def learning_rate_tuning(lr, rand_seed=42):
    loss_list = []
    torch.manual_seed(rand_seed)
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=lr)
    for t in range(10):
        opt.zero_grad() # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean() # Compute a scalar loss value
        loss_list.append(loss.cpu().item())
        loss.backward() # Run backward pass, which computes gradients
        opt.step()

    return loss_list


if __name__ == "__main__":
    # loss_1 = learning_rate_tuning(1)
    # loss_1e1 = learning_rate_tuning(1e1)
    # loss_1e2 = learning_rate_tuning(1e2)
    # loss_1e3 = learning_rate_tuning(1e3)
    # print(f"loss_1: {loss_1}")
    # print(f"loss_1e1: {loss_1e1}")
    # print(f"loss_1e2: {loss_1e2}")
    # print(f"loss_1e3: {loss_1e3}")
    torch.manual_seed(42)
    weights1 = torch.nn.Parameter(5 * torch.randn((10, 10)))
    weights2 = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights1, weights2], lr=0.001)
    print(opt.param_groups)
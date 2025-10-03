def gradient_clipping(params_list, max_l2_norm, epsilon=1e-6):
    """
    Enforce a limit on the norm of the gradient after each backward pass before taking an optimizer step.
    Given the gradient (for **all parameters**) g, we compute its L2 norm. If this norm is greater than a maximum value M, we scale g down by a factor of M / (L2(g) + epsilon). The modification should be in-place.
    :param params_list: list of **all parameters**;
    :param max_l2_norm: M value;
    :param epsilon: a small value added for numerical stability.
    """

    total_l2_norm_squared = 0.0
    for params in params_list:
        if params.grad is not None:
            total_l2_norm_squared += params.grad.data.pow(2).sum().item()

    total_l2_norm = total_l2_norm_squared ** 0.5

    if total_l2_norm > max_l2_norm:
        scale = max_l2_norm / (total_l2_norm + epsilon)
        for params in params_list:
            if params.grad is not None:
                params.grad.data *= scale


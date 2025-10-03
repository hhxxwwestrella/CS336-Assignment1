from math import cos, pi

def lr_cosine_schedule(t, alpha_max, alpha_min, T_w, T_c):
    """
    :param t: the current iteration
    :param alpha_max: the maximum learning rate
    :param alpha_min: the minimum (final) learning rate
    :param T_w: the number of warm-up iterations
    :param T_c: the **end** of cosine annealing iterations
    :return: alpha_t: the learning rate at iteration t
    The learning rate at iteration t is defined as:
    - Warm-up: if t < T_w, then alpha_t = (t/T_w) * alpha_max
    - Cosine annealing: if T_w <= t <= T_c, then alpha_t = alpha_min + (1/2) * (1 + cos(pi * (t-T_w)/(T_c-T_w)) * (alpha_max - alpha_min)
    - Post annealing: if t > T_c, then alpha_t = alpha_min
    """
    assert alpha_max >= alpha_min, "alpha_max must be >= alpha_min"
    assert 0 < T_w < T_c, "Please input 0 < T_w < T_c"

    if t < T_w: # warmup
        return (t / T_w) * alpha_max
    elif T_w <= t <= T_c: # cosine annealing
        return alpha_min + 0.5 * (1 + cos(pi * (t-T_w)/(T_c-T_w))) * (alpha_max - alpha_min)
    else:
        return alpha_min



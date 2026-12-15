"""The strongest canary DP-SGD allows: a gradient of norm exactly C along a
parameter that no real example can move (Nasr et al., 2021, 2023).

On sklearn's digits, input pixel 0 is zero in every image, so the weights
from pixel 0 to the hidden layer receive zero gradient from real data and
never affect the output. Along that coordinate the training run is exactly

    x_t = N(0, (sigma C)^2) + C * [canary sampled at step t]

independently for every step t, whatever the rest of the network does.
That makes it possible to simulate millions of audit trials exactly (the
experiment also checks the simulation against real DP-SGD runs).
"""
import numpy as np


def simulate(q, sigma, steps, trials, canary_in, rng, chunk=20_000):
    """Per-step noisy updates along the canary coordinate, in units of C.
    Returns an iterator of (trials_chunk, steps) arrays."""
    done = 0
    while done < trials:
        n = min(chunk, trials - done)
        x = rng.standard_normal((n, steps)) * sigma
        if canary_in:
            x += rng.random((n, steps)) < q
        done += n
        yield x


def llr_all_steps(x, q, sigma):
    """Neyman-Pearson statistic when every intermediate update is visible:
    sum over steps of log[(1 - q) + q exp((2x - 1) / (2 sigma^2))]."""
    return np.logaddexp(np.log1p(-q), np.log(q) + (2 * x - 1) / (2 * sigma**2)).sum(1)


def final_only(x):
    """Statistic when only the final model is visible: the sum of all updates
    (the coordinate's final value, up to the learning-rate scale)."""
    return x.sum(1)

"""Privacy accounting for DP-SGD: the Poisson-subsampled Gaussian mechanism,
composed over T steps, under add/remove-one adjacency.

Two accountants, written from the papers:

- RDP (Mironov, Talwar & Zhang, 2019): closed-form Renyi DP at integer
  orders and numerical integration at fractional ones, converted to (epsilon, delta) with the bound of Balle et al.
  (2020, Hypothesis testing interpretations), as Opacus does.
- PLD: the privacy loss distribution, discretised on a grid with every
  rounding done pessimistically, then composed by repeated FFT convolution
  (Koskela et al., 2020; Gopi et al., 2021). It is a numerical upper bound
  that is much closer to the truth than RDP.
"""
import math

import numpy as np
from scipy import signal, special, stats

# Fractional orders matter when epsilon is large: the best order is small.
ORDERS = [1.25, 1.5, 1.75] + [2 + i / 4 for i in range(41)] + list(range(13, 257))


# ---- RDP ---------------------------------------------------------------------
def rdp_sampled_gaussian(q, sigma, alpha):
    """RDP at integer order alpha of one step of the Poisson-subsampled Gaussian
    mechanism with sampling rate q and noise multiplier sigma (sensitivity 1).
    Mironov et al. (2019), Theorem 9 / eq. (3)."""
    if q == 0:
        return 0.0
    if q == 1:
        return alpha / (2 * sigma**2)
    k = np.arange(alpha + 1)
    log_terms = (special.gammaln(alpha + 1) - special.gammaln(k + 1) - special.gammaln(alpha - k + 1)
                 + (alpha - k) * math.log1p(-q) + k * math.log(q) + (k * k - k) / (2 * sigma**2))
    return float(special.logsumexp(log_terms) / (alpha - 1))


def rdp_sampled_gaussian_numeric(q, sigma, alpha, points=400_001):
    """RDP at any real order alpha > 1, by integrating
    E_Q[(P/Q)^alpha] = int P^alpha Q^(1-alpha) dx in log space, with
    P = (1-q) N(0, s^2) + q N(1, s^2) and Q = N(0, s^2). Used for
    fractional orders; checked against the closed form at integers."""
    s = sigma
    x = np.linspace(-60 * s, 60 * s + 1, points)
    log_q = stats.norm.logpdf(x, 0, s)
    log_p = np.logaddexp(math.log1p(-q) + log_q, math.log(q) + stats.norm.logpdf(x, 1, s))
    log_f = alpha * log_p + (1 - alpha) * log_q
    return float((special.logsumexp(log_f) + math.log(x[1] - x[0])) / (alpha - 1))


def rdp_at(q, sigma, alpha):
    if float(alpha).is_integer():
        return rdp_sampled_gaussian(q, sigma, int(alpha))
    return rdp_sampled_gaussian_numeric(q, sigma, alpha)


def rdp_epsilon(q, sigma, steps, delta, orders=ORDERS):
    """Smallest epsilon over orders, with the conversion
    eps = rdp + log((a-1)/a) - (log delta + log a) / (a - 1)."""
    best = math.inf
    for a in orders:
        rdp = steps * rdp_at(q, sigma, a)
        eps = rdp + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1)
        best = min(best, eps)
    return max(best, 0.0)


# ---- PLD ---------------------------------------------------------------------
class PLD:
    """A discrete privacy loss distribution: pmf over losses grid*i, plus the
    probability that the loss is infinite."""

    def __init__(self, pmf, offset, step, inf_mass):
        self.pmf, self.offset, self.step, self.inf_mass = pmf, offset, step, inf_mass

    @property
    def losses(self):
        return (self.offset + np.arange(len(self.pmf))) * self.step

    def compose(self, other, truncate):
        pmf = signal.fftconvolve(self.pmf, other.pmf).clip(min=0)
        out = PLD(pmf, self.offset + other.offset, self.step,
                  1 - (1 - self.inf_mass) * (1 - other.inf_mass))
        return out.truncate(truncate)

    def truncate(self, bound):
        """Keep losses in [-bound, bound]. Mass above goes to infinity and mass
        below is moved up to -bound; both can only increase delta."""
        lo, hi = round(-bound / self.step), round(bound / self.step)
        idx = self.offset + np.arange(len(self.pmf))
        above = self.pmf[idx > hi].sum()
        below = self.pmf[idx < lo].sum()
        keep = (idx >= lo) & (idx <= hi)
        pmf = self.pmf[keep]
        offset = int(idx[keep][0]) if keep.any() else lo
        if below > 0:
            if offset > lo:
                pmf = np.concatenate([np.zeros(offset - lo), pmf])
                offset = lo
            pmf[0] += below
        return PLD(pmf, offset, self.step, self.inf_mass + above)

    def delta(self, eps):
        """delta(eps) = P[L = inf] + E[(1 - e^(eps - L))_+]."""
        L = self.losses
        m = L > eps
        return float(self.inf_mass + (self.pmf[m] * -np.expm1(eps - L[m])).sum())

    def epsilon(self, delta, hi=100.0):
        lo = 0.0
        if self.delta(0.0) <= delta:
            return 0.0
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if self.delta(mid) <= delta else (mid, hi)
        return hi


def gaussian_mixture_pld(q, sigma, step=1e-4, remove=True, pessimistic=True, width=20.0):
    """PLD for one step of the subsampled Gaussian mechanism (sensitivity 1).

    remove=True:  P = (1-q) N(0, s^2) + q N(1, s^2),  Q = N(0, s^2)
    remove=False: P = N(0, s^2),  Q = (1-q) N(0, s^2) + q N(1, s^2)

    The loss L(x) = log P(x)/Q(x) is monotone in x, so P[L > l] is a Gaussian
    tail at the threshold x(l), computed exactly. The mass of L between two
    grid points goes to the upper one (pessimistic: an upper bound on delta)
    or the lower one (optimistic: a lower bound), so the true curve is
    bracketed. Mass beyond the x range (`width` sigmas out) is sent to
    infinity (pessimistic) or to the last grid point (optimistic).
    """
    s = sigma
    log1mq = math.log1p(-q) if q < 1 else -math.inf

    def log_mix(x):
        a = stats.norm.logpdf(x, 1, s) + math.log(q)
        return a if q == 1 else np.logaddexp(log1mq + stats.norm.logpdf(x, 0, s), a)

    def loss(x):
        base = stats.norm.logpdf(x, 0, s)
        return log_mix(x) - base if remove else base - log_mix(x)

    def sf_P(x):  # P[X > x] for X ~ P
        if remove:
            return (1 - q) * stats.norm.sf(x, 0, s) + q * stats.norm.sf(x, 1, s)
        return stats.norm.sf(x, 0, s)

    def cdf_P(x):
        if remove:
            return (1 - q) * stats.norm.cdf(x, 0, s) + q * stats.norm.cdf(x, 1, s)
        return stats.norm.cdf(x, 0, s)

    xs = np.linspace(-width * s, width * s + 1, 200_001)
    ls = loss(xs)
    increasing = ls[-1] > ls[0]
    if not increasing:
        xs, ls = xs[::-1], ls[::-1]
    lo_i, hi_i = math.floor(ls[0] / step), math.ceil(ls[-1] / step)
    grid = np.arange(lo_i, hi_i + 1) * step
    x_at = np.interp(grid, ls, xs)
    tail = sf_P(x_at) if increasing else cdf_P(x_at)  # P[L > grid[i]]
    pmf = np.empty(len(grid))
    pmf[1:] = tail[:-1] - tail[1:]
    pmf[0] = 1 - tail[0]
    pmf = pmf.clip(min=0)
    if pessimistic:
        # Mass in (grid[i-1], grid[i]] sits at grid[i]; the far tail is infinite.
        return PLD(pmf, lo_i, step, float(tail[-1]))
    # Optimistic: mass in (grid[i-1], grid[i]] sits at grid[i-1]; far tail at grid[-1].
    opt = np.zeros(len(grid))
    opt[:-1] = pmf[1:]
    opt[0] += pmf[0]
    opt[-1] += tail[-1]
    return PLD(opt, lo_i, step, 0.0)


def pld_epsilon(q, sigma, steps, delta, step=1e-4, truncate=60.0, pessimistic=True):
    """epsilon for T steps: the max over the add and remove directions.
    pessimistic=True gives an upper bound, False a lower bound."""
    return max(compose(gaussian_mixture_pld(q, sigma, step, remove, pessimistic), steps, truncate).epsilon(delta)
               for remove in (True, False))


def pld_delta(q, sigma, steps, eps, step=1e-4, truncate=60.0, pessimistic=True):
    return max(compose(gaussian_mixture_pld(q, sigma, step, remove, pessimistic), steps, truncate).delta(eps)
               for remove in (True, False))


def compose(pld, times, truncate):
    """pld composed with itself `times` times, by repeated squaring."""
    result, power = None, pld.truncate(truncate)
    while times:
        if times & 1:
            result = power if result is None else result.compose(power, truncate)
        times >>= 1
        if times:
            power = power.compose(power, truncate)
    return result


def gaussian_delta(eps, sigma):
    """Exact delta(eps) of the Gaussian mechanism with sensitivity 1
    (Balle & Wang, 2018, Theorem 8)."""
    a = 1 / (2 * sigma)
    return stats.norm.cdf(-eps * sigma + a) - math.exp(eps) * stats.norm.cdf(-eps * sigma - a)


def calibrate_sigma(q, steps, eps, delta, accountant="pld", iterations=20):
    """Smallest noise multiplier (to ~0.2%) that gives (eps, delta)-DP for this
    schedule. The PLD search uses a coarse grid, which is still an upper bound."""
    if accountant == "pld":
        f = lambda q_, s_, t_, d_: pld_epsilon(q_, s_, t_, d_, step=2e-4)
    else:
        f = rdp_epsilon
    lo, hi = 0.3, 50.0
    for _ in range(iterations):
        mid = (lo * hi) ** 0.5
        lo, hi = (lo, mid) if f(q, mid, steps, delta) <= eps else (mid, hi)
    return hi

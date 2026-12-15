import math

import numpy as np
import torch
from scipy import integrate, stats

from src.accountant import (compose, gaussian_delta, gaussian_mixture_pld, pld_epsilon,
                            rdp_epsilon, rdp_sampled_gaussian)
from src.attacks import epsilon_lower_bound, lira_scores, roc
from src.canary import final_only, llr_all_steps, simulate
from src.dpsgd import MLPs, dp_sgd, per_example_grads_parts


def test_rdp_matches_numerical_integral():
    q, s = 0.1, 1.2
    for a in (2, 5, 9):
        p = lambda x: (1 - q) * stats.norm.pdf(x, 0, s) + q * stats.norm.pdf(x, 1, s)
        f = lambda x: stats.norm.pdf(x, 0, s) * (p(x) / stats.norm.pdf(x, 0, s)) ** a
        numeric = math.log(integrate.quad(f, -40, 40, limit=200)[0]) / (a - 1)
        assert math.isclose(rdp_sampled_gaussian(q, s, a), numeric, rel_tol=1e-8)


def test_pld_brackets_the_exact_gaussian_mechanism():
    # 16 compositions of sigma=4 equal one Gaussian mechanism with sigma=1.
    hi = compose(gaussian_mixture_pld(1.0, 4.0), 16, 60.0)
    lo = compose(gaussian_mixture_pld(1.0, 4.0, pessimistic=False), 16, 60.0)
    for eps in (0.25, 1.0, 2.0):
        exact = gaussian_delta(eps, 1.0)
        assert lo.delta(eps) <= exact <= hi.delta(eps)
        assert hi.delta(eps) - lo.delta(eps) < 1e-3


def test_pld_is_tighter_than_rdp():
    q, s, T = 0.05, 1.0, 300
    assert pld_epsilon(q, s, T, 1e-5) < rdp_epsilon(q, s, T, 1e-5)


def test_ghost_norms_and_clipped_sum_match_autograd():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    M, N, d, C = 2, 9, 6, 4
    X = torch.randn(N, d, dtype=torch.float64)
    Y = torch.randint(C, (N,))
    model = MLPs(M, d, 5, C, g)
    for p in model.params():
        p.data = p.data.double()
    _, _, _, sq = per_example_grads_parts(model, X.expand(M, -1, -1), Y.expand(M, -1))
    before = [p.clone() for p in model.params()]
    members = torch.ones(M, N, dtype=torch.bool)
    clip, lr = 0.3, 0.1
    # q = 1: every example is in the batch, so the update is deterministic.
    dp_sgd(model, X, Y, members, steps=1, q=1.0, lr=lr, clip=clip, sigma=0.0, generator=g)
    for m in range(M):
        total = [torch.zeros_like(p[m]) for p in before]
        for i in range(N):
            ps = [p[m].clone().requires_grad_() for p in before]
            z = torch.tanh(X[i] @ ps[0] + ps[1]) @ ps[2] + ps[3]
            grads = torch.autograd.grad(torch.nn.functional.cross_entropy(z[None], Y[i : i + 1]), ps)
            norm = torch.sqrt(sum((gr * gr).sum() for gr in grads))
            assert torch.isclose(norm * norm, sq[m, i])
            for t, gr in zip(total, grads):
                t += gr * min(1.0, clip / norm.item())
        for b, after, t in zip(before, model.params(), total):
            assert torch.allclose(after[m], b[m] - lr * t / N)


def test_lira_finds_planted_members():
    rng = np.random.default_rng(0)
    M, N = 32, 200
    members = np.zeros((M, N), bool)
    for i in range(N):
        members[rng.permutation(M)[: M // 2], i] = True
    base = rng.normal(0, 1, N)
    conf = base + rng.normal(0, 0.3, (M, N)) + 1.0 * members
    fpr, tpr, auc = roc(lira_scores(conf, members).ravel(), members.ravel())
    assert auc > 0.95


def test_audit_bound_is_sound_for_a_gaussian_mechanism():
    # One Gaussian mechanism with sigma=2: epsilon at delta=1e-5 is about 2.2.
    rng = np.random.default_rng(0)
    sigma = 2.0
    ins = rng.normal(1, sigma, 200_000)
    outs = rng.normal(0, sigma, 200_000)
    lb, _ = epsilon_lower_bound(ins, outs, 1e-5)
    true_eps = pld_epsilon(1.0, sigma, 1, 1e-5, step=1e-5)
    assert 0 < lb <= true_eps


def test_canary_statistics():
    rng = np.random.default_rng(0)
    x_in = next(simulate(0.1, 1.0, 50, 4000, True, rng))
    x_out = next(simulate(0.1, 1.0, 50, 4000, False, rng))
    assert final_only(x_in).mean() > final_only(x_out).mean()
    _, _, auc = roc(np.concatenate([llr_all_steps(x_in, 0.1, 1.0), llr_all_steps(x_out, 0.1, 1.0)]),
                    np.r_[np.ones(4000), np.zeros(4000)])
    _, _, auc_final = roc(np.concatenate([final_only(x_in), final_only(x_out)]), np.r_[np.ones(4000), np.zeros(4000)])
    assert auc >= auc_final - 0.01  # the likelihood ratio is the optimal test


def test_fractional_order_integral_matches_closed_form():
    from src.accountant import rdp_sampled_gaussian_numeric
    for a in (2, 4, 9):
        assert math.isclose(rdp_sampled_gaussian_numeric(0.05, 1.1, a), rdp_sampled_gaussian(0.05, 1.1, a), rel_tol=1e-6)

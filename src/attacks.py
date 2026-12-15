"""Membership inference and privacy auditing.

LiRA (Carlini et al., 2022, "Membership Inference Attacks From First
Principles"), online version: for each example, fit one Gaussian to the
logit-scaled confidence of shadow models trained *with* it and one to
models trained *without* it, then score the target model by likelihood
ratio. Every model takes a turn as the target; the others are its shadows.

Auditing turns an attack into a statistical lower bound on epsilon
(Jagielski et al., 2020; Nasr et al., 2021): if an (eps, delta)-DP
algorithm is run with and without a canary, every test that tells the two
apart must satisfy TPR <= e^eps FPR + delta (and the same with the roles of
the errors swapped). Clopper-Pearson intervals make the bound hold with
95% confidence.
"""
import math

import numpy as np
from scipy import stats


def logit_confidence(logits, labels):
    """log(p_y / (1 - p_y)), computed stably from logits. (M, N, C) -> (M, N)."""
    z = logits.astype(np.float64)
    correct = np.take_along_axis(z, labels[None, :, None], -1)[..., 0]
    others = z.copy()
    np.put_along_axis(others, labels[None, :, None], -np.inf, -1)
    rest = np.logaddexp.reduce(others, axis=-1)
    return correct - rest


def lira_scores(conf, members):
    """conf, members: (M, N). Returns (M, N) LiRA scores, target = each model
    in turn, shadows = all other models."""
    M, N = conf.shape
    scores = np.empty_like(conf)
    m = members.astype(bool)
    for t in range(M):
        others = np.ones(M, bool)
        others[t] = False
        c, mem = conf[others], m[others]
        n_in = mem.sum(0)
        n_out = (~mem).sum(0)
        mu_in = np.where(mem, c, 0).sum(0) / n_in
        mu_out = np.where(~mem, c, 0).sum(0) / n_out
        var_in = np.where(mem, (c - mu_in) ** 2, 0).sum(0) / (n_in - 1)
        var_out = np.where(~mem, (c - mu_out) ** 2, 0).sum(0) / (n_out - 1)
        # A floor on the variance keeps an example whose shadows all agree
        # from giving an infinite score.
        floor = 1e-4
        scores[t] = (stats.norm.logpdf(conf[t], mu_in, np.sqrt(var_in + floor))
                     - stats.norm.logpdf(conf[t], mu_out, np.sqrt(var_out + floor)))
    return scores


def roc(scores, labels):
    """FPR, TPR arrays (thresholds sweeping high to low) and AUC."""
    order = np.argsort(-scores, kind="stable")
    y = labels[order].astype(bool)
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    tpr = np.concatenate([[0], tp / y.sum()])
    fpr = np.concatenate([[0], fp / (~y).sum()])
    auc = np.trapezoid(tpr, fpr)
    return fpr, tpr, auc


def tpr_at(fpr, tpr, target):
    """Highest TPR with FPR <= target."""
    return float(tpr[fpr <= target].max())


def clopper_pearson(k, n, alpha):
    """One-sided upper (1 - alpha) confidence bound for a binomial rate."""
    return 1.0 if k >= n else float(stats.beta.ppf(1 - alpha, k + 1, n - k))


def epsilon_lower_bound(scores_in, scores_out, delta, alpha=0.05, rng=None):
    """Empirical epsilon lower bound from a distinguishing test.

    The threshold is chosen on one half of the trials and the bound computed
    on the other half, so choosing it does not bias the bound. Both error
    rates get a one-sided Clopper-Pearson upper bound at level alpha / 2
    each (so the bound holds with probability >= 1 - alpha).
    """
    rng = rng or np.random.default_rng(0)
    a, b = rng.permutation(scores_in), rng.permutation(scores_out)
    sel_in, ev_in = a[: len(a) // 2], a[len(a) // 2:]
    sel_out, ev_out = b[: len(b) // 2], b[len(b) // 2:]

    def bound(fp, fn, n_out, n_in):
        fpr_hi = clopper_pearson(fp, n_out, alpha / 2)
        fnr_hi = clopper_pearson(fn, n_in, alpha / 2)
        cands = []
        if fpr_hi > 0 and 1 - delta - fnr_hi > 0:
            cands.append(math.log((1 - delta - fnr_hi) / fpr_hi))
        if fnr_hi > 0 and 1 - delta - fpr_hi > 0:
            cands.append(math.log((1 - delta - fpr_hi) / fnr_hi))
        return max(cands + [0.0])

    # Choose the threshold that maximises the bound on the selection half.
    thresholds = np.unique(np.concatenate([sel_in, sel_out]))
    if len(thresholds) > 2000:
        thresholds = np.quantile(thresholds, np.linspace(0, 1, 2000))
    best_t, best = thresholds[0], -1.0
    sorted_in, sorted_out = np.sort(sel_in), np.sort(sel_out)
    for t in thresholds:
        fp = len(sorted_out) - np.searchsorted(sorted_out, t, side="right")
        fn = np.searchsorted(sorted_in, t, side="right")
        e = bound(fp, fn, len(sel_out), len(sel_in))
        if e > best:
            best, best_t = e, t
    fp = int((ev_out > best_t).sum())
    fn = int((ev_in <= best_t).sum())
    return bound(fp, fn, len(ev_out), len(ev_in)), float(best_t)


def dp_tpr_bound(fpr, eps_delta_curve):
    """Largest TPR at a given FPR allowed by an (eps, delta(eps)) curve:
    min over eps of e^eps * FPR + delta(eps), capped at 1."""
    return float(min(1.0, min(math.exp(e) * fpr + d for e, d in eps_delta_curve)))

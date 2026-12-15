"""DP-SGD on sklearn's digits: what each epsilon costs in accuracy, what a
state-of-the-art membership inference attack still gets through, and how
tight the privacy accounting is under four threat models.

    python experiment.py     # writes metrics.json, ~1 h on an M4 CPU

No download: the digits dataset ships with scikit-learn. Every number in
the README comes from metrics.json.
"""
import json
import math
import pathlib
import time

import numpy as np
import torch
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from src.accountant import calibrate_sigma, pld_delta, pld_epsilon, rdp_epsilon
from src.attacks import (dp_tpr_bound, epsilon_lower_bound, lira_scores, logit_confidence, roc,
                         tpr_at)
from src.canary import final_only, llr_all_steps, simulate
from src.dpsgd import MLPs, dp_sgd, predict

ROOT = pathlib.Path(__file__).resolve().parent
DELTA = 1e-5
Q = 0.05  # Poisson sampling rate: expected batch of 35 from 700 examples
EPOCHS = 40
STEPS = int(EPOCHS / Q)  # 800
HIDDEN = 64
CLIP = 1.0
EPSILONS = [8.0, 4.0, 2.0, 1.0]
LRS = [0.03, 0.06, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
SHADOWS = 64
AUDIT_SIM_TRIALS = 1_000_000
AUDIT_REAL_TRIALS = 500


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def data():
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    X_pool, X_rest, y_pool, y_rest = train_test_split(X, y, train_size=1400, stratify=y, random_state=0)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=200, stratify=y_rest, random_state=0)
    t = lambda a: torch.tensor(a)
    return t(X_pool), t(y_pool), t(X_val), t(y_val), t(X_test), t(y_test)


def balanced_members(M, N, rng):
    """(M, N) membership: every example is in exactly half of the models."""
    m = np.zeros((M, N), bool)
    for i in range(N):
        m[rng.permutation(M)[: M // 2], i] = True
    return torch.tensor(m)


def train(config, X, y, members, lr, seed, **kw):
    g = torch.Generator().manual_seed(seed)
    model = MLPs(members.shape[0], X.shape[1], HIDDEN, 10, g)
    clip = None if config["name"] == "non-private" else CLIP
    return dp_sgd(model, X, y, members, STEPS, Q, lr, clip, config["sigma"], g, **kw)


def accuracy(model, X, y):
    return (predict(model, X).argmax(-1) == y).float().mean(1).numpy()


def accounting():
    """Noise for each target epsilon, and what each accountant says about it."""
    configs = [{"name": "non-private", "sigma": 0.0, "epsilon": math.inf},
               {"name": "clip only", "sigma": 0.0, "epsilon": math.inf}]
    for eps in EPSILONS:
        sigma = calibrate_sigma(Q, STEPS, eps, DELTA, "pld")
        configs.append({
            "name": f"eps={eps:g}", "sigma": sigma, "epsilon": eps,
            "pld_epsilon_upper": pld_epsilon(Q, sigma, STEPS, DELTA, step=2e-5),
            "pld_epsilon_lower": pld_epsilon(Q, sigma, STEPS, DELTA, step=2e-5, pessimistic=False),
            "rdp_epsilon": rdp_epsilon(Q, sigma, STEPS, DELTA),
            "sigma_needed_by_rdp": calibrate_sigma(Q, STEPS, eps, DELTA, "rdp"),
        })
        log(configs[-1])
    return configs


def tune(configs, X, y, Xv, yv):
    """Pick each setting's learning rate on the validation split."""
    rng = np.random.default_rng(1)
    members = torch.tensor(rng.random((8, len(X))) < 0.5)
    for c in configs:
        scores = {lr: float(accuracy(train(c, X, y, members, lr, seed=100), Xv, yv).mean()) for lr in LRS}
        c["lr"] = max(scores, key=scores.get)
        c["validation_accuracy_by_lr"] = scores
        log(c["name"], scores)


def membership(configs, X, y, Xt, yt):
    rng = np.random.default_rng(2)
    members = balanced_members(SHADOWS, len(X), rng)
    out = {}
    for c in configs:
        start = time.time()
        model = train(c, X, y, members, c["lr"], seed=200)
        conf = logit_confidence(predict(model, X).numpy(), y.numpy())
        lira = lira_scores(conf, members.numpy())
        m = members.numpy().ravel()
        fpr, tpr, auc = roc(lira.ravel(), m)
        # LOSS attack (Yeom et al., 2018) for comparison: higher confidence = member.
        lfpr, ltpr, lauc = roc(conf.ravel(), m)
        res = {
            "test_accuracy_mean": float(accuracy(model, Xt, yt).mean()),
            "test_accuracy_std": float(accuracy(model, Xt, yt).std()),
            "train_accuracy_mean": float(np.mean([(predict(model, X)[i].argmax(-1) == y)[members[i]].float().mean() for i in range(SHADOWS)])),
            "lira_auc": auc, "lira_tpr_at_0.1%_fpr": tpr_at(fpr, tpr, 1e-3), "lira_tpr_at_1%_fpr": tpr_at(fpr, tpr, 1e-2),
            "loss_attack_auc": lauc, "loss_attack_tpr_at_1%_fpr": tpr_at(lfpr, ltpr, 1e-2),
            "seconds": round(time.time() - start, 1),
        }
        if math.isfinite(c["epsilon"]):
            curve = [(e, pld_delta(Q, c["sigma"], STEPS, e, step=2e-4)) for e in np.linspace(0, c["epsilon"] * 1.5, 31)]
            res["dp_bound_tpr_at_0.1%_fpr"] = dp_tpr_bound(1e-3, curve)
            res["dp_bound_tpr_at_1%_fpr"] = dp_tpr_bound(1e-2, curve)
        out[c["name"]] = res
        log(c["name"], res)
    return out


def canary_gradient():
    """Norm-C gradient on the weight from always-zero pixel 0 to hidden unit 0."""
    G = [torch.zeros(64, HIDDEN), torch.zeros(HIDDEN), torch.zeros(HIDDEN, 10), torch.zeros(10)]
    G[0][0, 0] = CLIP
    return G


def audits(configs, X, y, Xt, yt):
    rng = np.random.default_rng(3)
    D = torch.tensor(rng.random(len(X)) < 0.5)  # one fixed training set
    # Natural canary: a held-out test image with a wrong label.
    idx = 0
    cx, cy = Xt[idx], (yt[idx] + 5) % 10
    Xc, yc = torch.cat([X, cx[None]]), torch.cat([y, cy[None]])
    out = {}
    for c in configs:
        if c["name"] == "non-private":
            continue
        res = {"theory_epsilon_upper": c.get("pld_epsilon_upper", math.inf)}
        sigma = c["sigma"]
        if sigma > 0:
            stats_in, stats_out = [], []
            for canary_in, acc in ((True, stats_in), (False, stats_out)):
                for x in simulate(Q, sigma, STEPS, AUDIT_SIM_TRIALS, canary_in, np.random.default_rng(10 + canary_in)):
                    acc.append((llr_all_steps(x, Q, sigma), final_only(x)))
            for j, name in enumerate(("white_box_all_steps", "white_box_final_model")):
                ins = np.concatenate([a[j] for a in stats_in])
                outs = np.concatenate([a[j] for a in stats_out])
                res[f"{name}_simulated_epsilon_lower"] = epsilon_lower_bound(ins, outs, DELTA)[0]
            # Real DP-SGD runs with the gradient canary, to check the simulation.
            M = AUDIT_REAL_TRIALS
            member = torch.arange(2 * M) < M
            members = D.expand(2 * M, -1)
            record = []
            train(c, X, y, members, c["lr"], seed=300, canary_gradient=canary_gradient(),
                  canary_member=member, record=record)
            x = (torch.stack(record, 1) / CLIP).numpy()  # (2M, steps), units of C
            sim_in = np.concatenate(list(simulate(Q, sigma, STEPS, 20_000, True, np.random.default_rng(12))))
            sim_out = np.concatenate(list(simulate(Q, sigma, STEPS, 20_000, False, np.random.default_rng(13))))
            res["real_vs_simulated_ks_pvalue_in"] = float(stats.ks_2samp(x[:M].sum(1), sim_in.sum(1)).pvalue)
            res["real_vs_simulated_ks_pvalue_out"] = float(stats.ks_2samp(x[M:].sum(1), sim_out.sum(1)).pvalue)
            llr = llr_all_steps(x, Q, sigma)
            res["white_box_all_steps_real_epsilon_lower"] = epsilon_lower_bound(llr[:M], llr[M:], DELTA)[0]
        # Black box: only the final model's output on the natural canary.
        M = AUDIT_REAL_TRIALS
        member = torch.arange(2 * M) < M
        members = torch.cat([D.expand(2 * M, -1), member[:, None]], 1)
        model = train(c, Xc, yc, members, c["lr"], seed=400)
        conf = logit_confidence(predict(model, cx[None]).numpy(), cy[None].numpy())[:, 0]
        res["black_box_natural_canary_epsilon_lower"] = epsilon_lower_bound(conf[:M], conf[M:], DELTA)[0]
        fpr, tpr, auc = roc(conf, member.numpy())
        res["black_box_natural_canary_auc"] = auc
        out[c["name"]] = res
        log(c["name"], res)
    return out


def main():
    torch.manual_seed(0)
    X, y, Xv, yv, Xt, yt = data()
    configs = accounting()
    tune(configs, X, y, Xv, yv)
    metrics = {"setup": {"pool": len(X), "validation": len(Xv), "test": len(Xt), "q": Q, "steps": STEPS,
                         "epochs": EPOCHS, "hidden": HIDDEN, "clip": CLIP, "delta": DELTA,
                         "shadow_models": SHADOWS, "audit_simulated_trials_per_world": AUDIT_SIM_TRIALS,
                         "audit_real_trials_per_world": AUDIT_REAL_TRIALS},
               "configs": configs}
    metrics["membership_inference"] = membership(configs, X, y, Xt, yt)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    metrics["audits"] = audits(configs, X, y, Xt, yt)
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()

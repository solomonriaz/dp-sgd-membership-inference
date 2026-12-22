# dp-sgd-membership-inference

[![tests](https://github.com/solomonriaz/dp-sgd-membership-inference/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/dp-sgd-membership-inference/actions/workflows/tests.yml)

Differentially private training (DP-SGD) written from scratch. It asks
three questions:

1. What does each privacy level cost in accuracy?
2. What does the strongest known membership inference attack still get
   through?
3. How close do real attacks come to the guarantee, under four threat
   models?

The privacy accountants, per-example clipping, the LiRA attack and the
audits are all implemented here, without Opacus or TensorFlow Privacy.
Everything runs on scikit-learn's bundled digits dataset, so there is
nothing to download.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Stronger privacy costs accuracy, slowly at first. no privacy 96.2%; ε = 8 93.7%; ε = 4 92.3%; ε = 2 89.7%; ε = 1 80.7%">
</picture>

## What is in it

- **Two accountants** (`src/accountant.py`) for Poisson-subsampled
  DP-SGD under add/remove-one adjacency:
  - **RDP** (Mironov et al., 2019), the classic DP-SGD accountant, over
    integer and fractional orders.
  - A numerical **privacy loss distribution** (PLD), composed by FFT
    convolution. Rounding is done both pessimistically and
    optimistically, so the true ε is bracketed from both sides.
  - The tests check RDP against numerical integration (agreement to
    1e−8). They also check that the PLD bracket contains the exact δ of
    the Gaussian mechanism (Balle & Wang, 2018).
  - As a separate check, Google's `dp-accounting` library (0.7.0) gives
    the same ε at every noise level used here: inside the PLD bracket,
    and within 0.01 of the RDP value.
- **DP-SGD for 1,000 models at once** (`src/dpsgd.py`). For a one-hidden-
  layer network, an example's gradient for each weight matrix is an outer
  product. Its norm is therefore |a|·|δ|, so per-example norms and the
  clipped sum need no per-example gradient tensors ("ghost clipping").
  Checked against autograd, example by example.
- **LiRA** (Carlini et al., 2022), online version (`src/attacks.py`),
  with 64 models in which every training example is in exactly half.
- **Audits.** Train with and without a canary many times, then turn the
  best distinguishing test into a 95%-confidence lower bound on ε, with
  Clopper–Pearson intervals. The threshold is chosen on one half of the
  trials and evaluated on the other.

## Setup

- **Data:** 1,797 handwritten digits (8×8).
  - 1,400 form the membership pool; each model trains on a random 700
    of them.
  - 197 are for validation and 200 for testing.
- **Model:** 64 → 64 tanh → 10.
- **Training:** Poisson sampling at q = 0.05 (expected batch 35) for
  800 steps (40 epochs), clipping norm 1, δ = 10⁻⁵.
- **Noise:** σ is calibrated to each target ε with the PLD accountant.
- **Learning rate:** chosen per setting on the validation split from
  0.03–8. That tuning is not included in ε.

## Results

From `metrics.json`, written by `python experiment.py`.

### Accounting: RDP overstates ε

| Target | σ | ε by PLD (true value bracketed) | ε by RDP, same σ | σ RDP needs for the target |
|---|---:|---:|---:|---:|
| ε = 8 | 1.115 | 7.91 – 7.93 | 8.67 | 1.165 (+4.5%) |
| ε = 4 | 1.749 | 3.91 – 3.93 | 4.27 | 1.835 (+4.9%) |
| ε = 2 | 3.061 | 1.91 – 1.93 | 2.10 | 3.183 (+4.0%) |
| ε = 1 | 5.792 | 0.91 – 0.93 | 1.01 | 5.831 (+0.7%) |

The labels in the tables below are the targets. The guarantee actually
delivered is slightly better (the PLD column), because σ was calibrated
on a coarser, still pessimistic grid. With RDP, the same model would have
been reported as 9% less private at ε = 8.

### Accuracy and membership inference

LiRA scores every one of the 64 models as the target, against all 1,400
pool examples (89,600 member/non-member guesses). Random guessing gives
a true-positive rate (TPR) equal to the false-positive rate (FPR).

| Training | Test accuracy | LiRA AUC | LiRA TPR at 0.1% FPR | LiRA TPR at 1% FPR | Most any attack could get at 0.1% FPR |
|---|---:|---:|---:|---:|---:|
| Non-private | 96.2% | 0.602 | **2.41%** | 5.73% | 100% |
| Clipping only | 96.3% | 0.612 | **2.43%** | 6.54% | 100% |
| ε = 8 | 93.7% | 0.546 | 0.08% | 1.50% | 6.67% |
| ε = 4 | 92.3% | 0.531 | 0.14% | 1.19% | 1.48% |
| ε = 2 | 89.7% | 0.520 | 0.10% | 1.14% | 0.49% |
| ε = 1 | 80.7% | 0.511 | 0.08% | 0.98% | 0.24% |

- **Without noise, LiRA finds members at 24× the chance rate** in the
  low-FPR regime that matters. A simple loss threshold (Yeom et al.,
  2018) sees almost nothing: its TPR at 1% FPR is 0.98%. Average-case
  metrics like that understate the risk.
- **Clipping alone does not help.** It changes accuracy and attack
  success very little. The noise is what protects.
- **Even ε = 8 brings LiRA to chance at 0.1% FPR,** for 2.5 points of
  accuracy. ε = 1 costs 15.5 points.
- **The guarantee is far from what this attack achieves.** At ε = 8, DP
  allows a TPR of up to 6.7% at 0.1% FPR, while LiRA gets 0.08%. A real
  digit is not a worst-case example. The audits measure how far apart
  the guarantee and reality are.

### Audits: how tight is the guarantee?

Each value is a 95%-confidence lower bound on ε that an attacker
*proved* in that threat model, next to the accountant's upper bound.

| Training | Accountant's ε | White box, all steps, gradient canary (1M sim. trials) | White box, final model only (1M sim.) | All steps, real DP-SGD runs (500) | Black box, mislabeled image (500) |
|---|---:|---:|---:|---:|---:|
| Clipping only | ∞ | — | — | — | **4.18** |
| ε = 8 | 7.93 | **5.15** | 4.36 | 1.59 | 0.51 |
| ε = 4 | 3.93 | **2.85** | 2.59 | 0.61 | 0.27 |
| ε = 2 | 1.93 | 1.17 | **1.45** | 0.14 | 0 |
| ε = 1 | 0.93 | **0.56** | 0.51 | 0 | 0 |

- **The worst case proves 60–75% of the accountant's ε.**
  - The canary is a gradient of norm exactly 1, on a weight that no real
    example can move: input pixel 0 is blank in every digit. That is the
    worst case DP-SGD has to cover (Nasr et al., 2021, 2023).
  - Along that weight, training is exactly a sequence of noisy Gaussian
    steps, so a million trials per world can be simulated cheaply.
  - 500 real DP-SGD runs per world have the same distribution as the
    simulation: Kolmogorov–Smirnov p-values are 0.11–0.39 with the
    canary and 0.39 without.
  - The remaining gap is about sample size, not the accountant. At
    δ = 10⁻⁵ the guarantee is decided by events rarer than one in
    100,000, and even a million trials barely reach that region. This is
    also why the "final model only" statistic can score above the
    optimal likelihood-ratio test at ε = 2: in that tail the two are
    within noise. A threshold search concentrated on the extreme tail
    (checked separately) moves these bounds by at most 0.15.
- **Fewer trials give far weaker bounds.** With 500 real training runs
  per world instead of a million simulated ones, the same attack proves
  only 1.59 at ε = 8.
- **A realistic attacker proves almost nothing.** With a natural canary
  (a held-out digit with a wrong label) and only the final model's output,
  the bound is 0.51 at ε = 8 and 0 at ε ≤ 2. Without noise, the same test
  separates the two worlds perfectly (AUC 1.0). Its 4.18 is close to the
  most (about 4.2) that 250 evaluation trials per world can certify.

**Takeaway:** the accounting is close to tight for the worst-case
adversary it is defined against. For real data and black-box access, the
measured leakage is far smaller.

## Run it

Needs Python 3.12 or newer (the pinned SciPy requires it).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q               # ~30 s
python experiment.py    # writes metrics.json; about 45 min on an M4 CPU
```

## Limitations

- **Small data, small model.** 700 training examples per model and a
  one-hidden-layer network. With more data, DP costs less accuracy.
- **Tuning is not private.** The learning rate was chosen on a validation
  split, and that search is not counted in ε (as in most DP papers).
- **The simulated audits rely on a blank input pixel.** That is exact for
  this network and dataset, and it was checked against real runs. It is
  not a general method for auditing any model.
- **One natural canary.** Other mislabeled or outlier examples would leak
  more or less.

## Data

The optical recognition of handwritten digits dataset (Alpaydin &
Kaynak, UCI), as bundled with scikit-learn (`sklearn.datasets.load_digits`).

## License

MIT, for the code in this repository.

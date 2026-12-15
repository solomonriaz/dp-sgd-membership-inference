"""DP-SGD (Abadi et al., 2016) for many small networks at once.

The network is a one-hidden-layer tanh MLP. For this shape the per-example
gradient norm has a closed form, so per-example gradients are never built:
for layer weights W with input a_i and output gradient d_i, the example's
gradient is the outer product a_i d_i^T, whose squared Frobenius norm is
|a_i|^2 |d_i|^2 (the "ghost clipping" identity; Goodfellow, 2015; Li et
al., 2022). The clipped sum is then one weighted matrix product.

Every tensor has a leading model axis M: models differ in training set,
initialisation, sampling and noise. Batches are Poisson samples: each
example joins each step independently with probability q, and the noisy
sum is divided by the *expected* batch size, which the accountant assumes.
"""
import math

import torch


class MLPs:
    def __init__(self, M, d_in, hidden, classes, generator):
        g = generator
        self.W1 = torch.randn(M, d_in, hidden, generator=g) / math.sqrt(d_in)
        self.b1 = torch.zeros(M, hidden)
        self.W2 = torch.randn(M, hidden, classes, generator=g) / math.sqrt(hidden)
        self.b2 = torch.zeros(M, classes)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, X):
        """X: (N, d) shared, or (M, N, d). Returns hidden (M, N, H), logits (M, N, C)."""
        if X.dim() == 2:
            h = torch.tanh(torch.einsum("nd,mdh->mnh", X, self.W1) + self.b1[:, None])
        else:
            h = torch.tanh(torch.bmm(X, self.W1) + self.b1[:, None])
        return h, torch.bmm(h, self.W2) + self.b2[:, None]


def per_example_grads_parts(model, X, Y):
    """Pieces of every example's gradient of the cross-entropy loss:
    returns h (M,N,H), d2 (M,N,C) and d1 (M,N,H), plus squared norms (M,N)."""
    h, z = model.forward(X)
    d2 = torch.softmax(z, -1)
    d2 = d2 - torch.nn.functional.one_hot(Y, z.shape[-1]).to(d2.dtype)
    d1 = torch.bmm(d2, model.W2.transpose(1, 2)) * (1 - h * h)
    x2 = (X * X).sum(-1)
    x2 = x2 if x2.dim() == 2 else x2[None]
    sq = (x2 + 1) * (d1 * d1).sum(-1) + ((h * h).sum(-1) + 1) * (d2 * d2).sum(-1)
    return h, d2, d1, sq


def dp_sgd(model, X, Y, members, steps, q, lr, clip, sigma, generator,
           canary_gradient=None, canary_member=None, record=None):
    """Train every model with DP-SGD.

    X (N, d), Y (N,): the shared pool. members (M, N) bool: model m's
    training set. clip=None disables clipping (and sigma must be 0): plain
    minibatch SGD with the same Poisson batches.

    canary_gradient: optional list of tensors shaped like one model's
    parameters, with total norm <= clip: an extra "example" whose gradient
    is this vector whenever it is sampled (Nasr et al., 2021). Models with
    canary_member[m] True include it.
    record: optional list; the parameters after every step are not stored,
    but record gets one (M,) tensor per step: the noisy update projected on
    the canary gradient's direction.
    """
    M, N = members.shape
    g = generator
    expected = q * members.sum(1).to(X.dtype)  # (M,)
    if canary_member is not None:
        expected = expected + q * canary_member.to(X.dtype)
    shared = X.dim() == 2
    rows = torch.arange(M)[:, None]
    for _ in range(steps):
        sampled = members & (torch.rand(M, N, generator=g) < q)
        # Gather each model's batch, padded to the largest one this step.
        count = sampled.sum(1)
        k = max(int(count.max()), 1)
        idx = torch.argsort((~sampled).to(torch.int8), dim=1, stable=True)[:, :k]
        valid = torch.arange(k)[None] < count[:, None]
        xb = X[idx] if shared else X[rows, idx]
        h, d2, d1, sq = per_example_grads_parts(model, xb, Y[idx])
        w = valid.to(X.dtype)
        if clip is not None:
            w = w * torch.clamp(clip / (sq.sqrt() + 1e-12), max=1.0)
        a1, a2 = d1 * w[..., None], d2 * w[..., None]
        grads = [torch.bmm(xb.transpose(1, 2), a1), a1.sum(1),
                 torch.bmm(h.transpose(1, 2), a2), a2.sum(1)]
        if canary_gradient is not None:
            hit = (canary_member & (torch.rand(M, generator=g) < q)).to(X.dtype)
            for G, c in zip(grads, canary_gradient):
                G += hit.view(-1, *[1] * c.dim()) * c
        if sigma > 0:
            for G in grads:
                G += sigma * clip * torch.randn(G.shape, generator=g)
        if record is not None:
            direction = torch.cat([c.flatten() for c in canary_gradient])
            flat = torch.cat([G.flatten(1) for G in grads], 1)
            record.append(flat @ direction / direction.norm())
        for P, G in zip(model.params(), grads):
            P -= lr * G / expected.view(-1, *[1] * (G.dim() - 1))
    return model


@torch.no_grad()
def predict(model, X):
    return model.forward(X)[1]

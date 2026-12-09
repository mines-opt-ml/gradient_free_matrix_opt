"""Checks for the Moreau-smoothed spectral objectives."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from obj_func.smoothed_ky_fan_regression import SmoothedKyFanRegression
from obj_func.smoothed_singular_value_sum import SmoothedSingularValueSum

M, N, R = 12, 8, 3
MUS = [0.01, 0.3, 2.0]


def make(kind, mu, rank=R):
    if kind == "kyfan":
        return SmoothedKyFanRegression(rank=rank, m=M, n=N, mu=mu, seed=0)
    return SmoothedSingularValueSum(rank=rank, mu=mu)


def shifted(f, X):
    """The matrix whose singular values the objective acts on."""
    return X - f.A if isinstance(f, SmoothedKyFanRegression) else X


# ---------------- independent reference implementations (numpy) ----------------


def reference_prox_kyfan(s, r, mu):
    """prox of mu * (sum of top r entries), via bisection on the dual projection."""
    y = np.clip(s / mu, 0, 1)
    if y.sum() > r:
        lo, hi = 0.0, s.max() / mu
        for _ in range(200):
            tau = 0.5 * (lo + hi)
            lo, hi = (tau, hi) if np.clip(s / mu - tau, 0, 1).sum() > r else (lo, tau)
        y = np.clip(s / mu - hi, 0, 1)
    return s - mu * y


def reference_prox_svs(s, r, mu):
    """prox of mu * 0.5 * (sum of top r squares), by enumerating pooled blocks."""
    n = len(s)

    def obj(y):
        top = np.sort(y)[::-1][:r]
        return 0.5 * mu * top @ top + 0.5 * np.sum((y - s) ** 2)

    y = s.copy()
    y[:r] = s[:r] / (1 + mu)
    cands = [y]
    for a in range(r):
        for b in range(r, n):
            t = s[a : b + 1].sum() / (b - a + 1 + mu * (r - a))
            y = s.copy()
            y[:a] = s[:a] / (1 + mu)
            y[a : b + 1] = t
            cands.append(y)
    return min(cands, key=obj)


def reference_envelope(f, X):
    s = np.linalg.svd(np.asarray(shifted(f, X)), compute_uv=False)
    if isinstance(f, SmoothedKyFanRegression):
        p = reference_prox_kyfan(s, f.rank, f.mu)
        g = p[: f.rank].sum()
    else:
        p = reference_prox_svs(s, f.rank, f.mu)
        g = 0.5 * np.sum(np.sort(p)[::-1][: f.rank] ** 2)
    return g + np.sum((s - p) ** 2) / (2 * f.mu)


# --------------------------------- tests ---------------------------------------


@pytest.mark.parametrize("kind", ["kyfan", "svs"])
@pytest.mark.parametrize("mu", MUS)
def test_value_matches_reference(kind, mu):
    f = make(kind, mu)
    for seed in range(5):
        X = jax.random.normal(jax.random.key(seed), (M, N))
        assert np.isclose(f._evaluate(X), reference_envelope(f, X), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["kyfan", "svs"])
@pytest.mark.parametrize("mu", MUS)
def test_gradient_matches_finite_differences_and_autodiff(kind, mu):
    f = make(kind, mu)
    X = jax.random.normal(jax.random.key(1), (M, N))
    D = jax.random.normal(jax.random.key(2), (M, N))
    G = f.gradient(X)
    h = 1e-6
    fd = (f._evaluate(X + h * D) - f._evaluate(X - h * D)) / (2 * h)
    assert np.isclose(fd, jnp.sum(G * D), rtol=1e-6, atol=1e-8)
    G_auto = jax.grad(f._evaluate)(X)
    assert np.allclose(G_auto, G, atol=1e-10)


@pytest.mark.parametrize("kind", ["kyfan", "svs"])
@pytest.mark.parametrize("mu", MUS)
def test_envelope_bounds(kind, mu):
    f = make(kind, mu)
    for seed in range(5):
        X = 3 * jax.random.normal(jax.random.key(seed), (M, N))
        e, fx = f._evaluate(X), f.unsmoothed_value(X)
        assert e <= fx + 1e-10
        lower = fx - R * mu / 2 if kind == "kyfan" else fx / (1 + mu)
        assert e >= lower - 1e-10


@pytest.mark.parametrize("kind", ["kyfan", "svs"])
def test_gradient_is_rank_r_and_exact_under_gap(kind):
    # Build X whose relevant spectrum has a large gap after the r-th value.
    mu = 0.1
    f = make(kind, mu)
    U, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(3), (M, N)))
    V, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(4), (N, N)))
    sigma = jnp.array([5.0, 4.0, 3.0, 1.0, 0.8, 0.5, 0.2, 0.1])
    Z = (U * sigma) @ V.T
    X = Z + f.A if kind == "kyfan" else Z
    G = f.gradient(X)
    assert np.sum(np.linalg.svd(np.asarray(G), compute_uv=False) > 1e-10) == R
    if kind == "kyfan":
        expected = U[:, :R] @ V[:, :R].T
    else:
        expected = (U[:, :R] * sigma[:R]) @ V[:, :R].T / (1 + mu)
    assert np.allclose(G, expected, atol=1e-10)


def test_kyfan_gradient_in_dual_ball():
    f = make("kyfan", 0.5)
    for seed in range(5):
        X = f.A + 0.3 * jax.random.normal(jax.random.key(seed), (M, N))
        s = np.linalg.svd(np.asarray(f.gradient(X)), compute_uv=False)
        assert s.max() <= 1 + 1e-10 and s.sum() <= R + 1e-10


def test_svs_low_rank_input():
    # rank(X) <= r: the objective is 0.5||X||_F^2, envelope gradient is X / (1 + mu).
    mu = 0.4
    f = make("svs", mu)
    X = jax.random.normal(jax.random.key(5), (M, 2)) @ jax.random.normal(jax.random.key(6), (2, N))
    assert np.allclose(f.gradient(X), X / (1 + mu), atol=1e-10)
    assert np.isclose(f._evaluate(X), 0.5 * jnp.sum(X**2) / (1 + mu))
    assert f._evaluate(jnp.zeros((M, N))) == 0
    assert np.allclose(f.gradient(jnp.zeros((M, N))), 0)


def test_kyfan_minimum_at_target():
    f = make("kyfan", 0.3)
    assert f._evaluate(f.A) == 0
    assert np.allclose(f.gradient(f.A), 0)


@pytest.mark.parametrize("kind", ["kyfan", "svs"])
def test_vectorized_calls_and_query_count(kind):
    f = make(kind, 0.2)
    f.noise = 0.0
    Xs = jax.random.normal(jax.random.key(7), (4, M, N))
    vals = f.call_vectorized(Xs, jax.random.key(8))
    assert f.get_number_of_queries() == 4
    assert np.allclose(vals, [f._evaluate(X) for X in Xs])

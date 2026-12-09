"""Helpers for Moreau envelopes of spectral functions.

For a spectral function F(X) = g(sigma(X)) with g absolutely symmetric, the
Moreau envelope is spectral too: if X = U diag(sigma) V^T then

    grad e_mu F(X) = U diag(psi) V^T,   psi = grad e_mu g(sigma),

(Lewis, "The convex analysis of unitarily invariant matrix functions", 1995).
For both smoothed objectives in this package, psi is obtained by solving a
scalar equation

    sum_i clip(a_i * x + b_i, 0, 1) = r

whose left-hand side is a nondecreasing piecewise-linear function of x. It is
solved exactly by evaluating at the breakpoints and interpolating, which keeps
everything jit- and vmap-compatible.
"""

import jax.numpy as jnp


def solve_capped_sum(a: jnp.ndarray, b: jnp.ndarray, target: float) -> jnp.ndarray:
    """Solve sum_i clip(a_i x + b_i, 0, 1) = target for x.

    Requires a_i >= 0, so the left-hand side phi(x) is nondecreasing. Entries
    with a_i == 0 contribute a constant clip(b_i, 0, 1). Returns the smallest
    root when phi crosses ``target``; if phi < target on every breakpoint,
    returns the largest breakpoint (callers handle that case).
    """
    safe_a = jnp.where(a > 0, a, 1.0)
    # phi changes slope where a_i x + b_i hits 0 or 1.
    breakpoints = jnp.concatenate(
        [jnp.where(a > 0, -b / safe_a, 0.0), jnp.where(a > 0, (1.0 - b) / safe_a, 0.0)]
    )
    breakpoints = jnp.sort(breakpoints)
    phis = jnp.sum(
        jnp.clip(a[None, :] * breakpoints[:, None] + b[None, :], 0.0, 1.0), axis=1
    )

    # phis is nondecreasing; the root lies between breakpoints k-1 and k,
    # where k is the number of breakpoints with phi < target.
    k = jnp.sum(phis < target)
    n_bp = breakpoints.shape[0]
    hi = jnp.clip(k, 0, n_bp - 1)
    lo = jnp.clip(k - 1, 0, n_bp - 1)
    x_lo, x_hi = breakpoints[lo], breakpoints[hi]
    p_lo, p_hi = phis[lo], phis[hi]
    denom = p_hi - p_lo
    frac = jnp.where(denom > 0, (target - p_lo) / jnp.where(denom > 0, denom, 1.0), 0.0)
    x = x_lo + frac * (x_hi - x_lo)
    return jnp.where(k == 0, breakpoints[0], x)

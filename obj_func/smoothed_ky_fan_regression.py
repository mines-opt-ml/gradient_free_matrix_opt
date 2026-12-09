"""Moreau envelope of the Ky Fan regression objective."""

import jax
import jax.numpy as jnp

from obj_func.ky_fan_regression import KyFanRegression
from obj_func.moreau_utils import solve_capped_sum


class SmoothedKyFanRegression(KyFanRegression):
    """Moreau envelope (parameter ``mu``) of X -> ||X - A||_(r), the Ky Fan r-norm.

        e_mu f(X) = min_Y ||Y - A||_(r) + ||X - Y||_F^2 / (2 mu).

    Uses the same target ``A`` as ``KyFanRegression`` for a given seed.

    Properties, with X - A = U diag(sigma) V^T:
      * grad e_mu f(X) = U diag(psi) V^T, psi = clip(sigma / mu - tau, 0, 1),
        where tau >= 0 is the smallest value with sum(psi) <= r. The gradient is
        (1/mu)-Lipschitz in Frobenius norm.
      * If sigma_r - sigma_{r+1} >= mu the gradient equals U_r V_r^T, the gradient
        of the unsmoothed objective. Otherwise its rank is r plus the number of
        singular values within a window of width mu around sigma_r. Always
        ||grad||_2 <= 1 and ||grad||_* <= r.
      * Same minimizers and minimum value as the unsmoothed objective, and
        f - r mu / 2 <= e_mu f <= f.
    """

    def __init__(
        self,
        rank: int,
        m: int,
        n: int,
        mu: float,
        seed: int = 0,
        noise: float = 0.0,
    ):
        if mu <= 0:
            raise ValueError("Smoothing parameter mu must be positive.")
        super().__init__(rank=rank, m=m, n=n, seed=seed, noise=noise)
        self.mu = mu
        self.is_convex = True

    def _psi(self, sigma: jnp.ndarray) -> jnp.ndarray:
        """Singular values of the envelope gradient, given singular values of X - A."""
        # psi = clip(sigma/mu + u, 0, 1) with u = -tau <= 0 the largest value
        # keeping sum(psi) <= r.
        u = solve_capped_sum(jnp.ones_like(sigma), sigma / self.mu, self.rank)
        u = jnp.minimum(u, 0.0)
        return jnp.clip(sigma / self.mu + u, 0.0, 1.0)

    def _envelope_from_singular_values(self, sigma: jnp.ndarray) -> jnp.ndarray:
        # Prox point (in singular values) held constant: by Danskin's theorem the
        # derivative of this expression in sigma is psi, so jax.grad is exact.
        prox = jax.lax.stop_gradient(sigma - self.mu * self._psi(sigma))
        return jnp.sum(prox[: self.rank]) + jnp.sum((sigma - prox) ** 2) / (2 * self.mu)

    def _evaluate(self, X: jnp.ndarray, key: jax.Array = None) -> jnp.ndarray:
        value = self._envelope_from_singular_values(jnp.linalg.svdvals(X - self.A))
        if key is None:
            return value
        return value + self.noise * jax.random.normal(key, shape=())

    def gradient(self, X: jnp.ndarray, key: jax.Array = None) -> jnp.ndarray:
        """Closed-form gradient of the envelope (noise-free)."""
        U, sigma, Vt = jnp.linalg.svd(X - self.A, full_matrices=False)
        return (U * self._psi(sigma)) @ Vt

    def unsmoothed_value(self, X: jnp.ndarray) -> jnp.ndarray:
        """The nonsmooth objective ||X - A||_(r), without noise or query counting."""
        return self._kyfan(X - self.A)

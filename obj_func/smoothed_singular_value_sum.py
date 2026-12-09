"""Moreau envelope of the singular-value-sum objective."""

import jax
import jax.numpy as jnp

from obj_func.moreau_utils import solve_capped_sum
from obj_func.singular_value_sum import SingularValueSum


class SmoothedSingularValueSum(SingularValueSum):
    """Moreau envelope (parameter ``mu``) of f(X) = 0.5 * sum_{i<=r} sigma_i(X)^2.

        e_mu f(X) = min_Y f(Y) + ||X - Y||_F^2 / (2 mu).

    Properties, with X = U diag(sigma) V^T:
      * grad e_mu f(X) = U diag(psi) V^T with
            psi_i = max(0, min((sigma_i - t) / mu, sigma_i / (1 + mu))),
        where t > 0 solves sum_i clip((sigma_i / t - 1) / mu, 0, 1) = r. The
        gradient is (1/mu)-Lipschitz in Frobenius norm.
      * If sigma_{r+1} <= sigma_r / (1 + mu) the gradient is X_r / (1 + mu), with
        X_r the best rank-r approximation of X, so it has rank exactly r.
        Otherwise the rank is r plus the number of singular values within a
        factor (1 + mu) of the threshold. The gap condition is scale invariant.
      * Same minimizer (X = 0) and minimum value as f, and
        f / (1 + mu) <= e_mu f <= f.
    """

    def __init__(self, rank: int, mu: float, noise: float = 0.0):
        if mu <= 0:
            raise ValueError("Smoothing parameter mu must be positive.")
        super().__init__(rank=rank, noise=noise)
        self.mu = mu

    def _psi(self, sigma: jnp.ndarray) -> jnp.ndarray:
        """Singular values of the envelope gradient, given singular values of X."""
        # With s = 1/t the weights clip((sigma_i s - 1)/mu, 0, 1) are nondecreasing
        # in s. If X has rank <= r the equation has no root and the solver returns
        # the largest breakpoint, where every nonzero sigma_i has weight 1, giving
        # psi = sigma / (1 + mu) as required.
        s = solve_capped_sum(sigma / self.mu, -jnp.ones_like(sigma) / self.mu, self.rank)
        t = jnp.where(s > 0, 1.0 / jnp.where(s > 0, s, 1.0), jnp.inf)
        return jnp.maximum(0.0, jnp.minimum((sigma - t) / self.mu, sigma / (1 + self.mu)))

    def _envelope_from_singular_values(self, sigma: jnp.ndarray) -> jnp.ndarray:
        # Prox point (in singular values) held constant: by Danskin's theorem the
        # derivative of this expression in sigma is psi, so jax.grad is exact.
        # The prox map is monotone in sigma, so its first r entries are its largest.
        prox = jax.lax.stop_gradient(sigma - self.mu * self._psi(sigma))
        return 0.5 * jnp.sum(prox[: self.rank] ** 2) + jnp.sum((sigma - prox) ** 2) / (2 * self.mu)

    def _evaluate(self, X: jnp.ndarray, key: jax.Array = None) -> jnp.ndarray:
        value = self._envelope_from_singular_values(jnp.linalg.svdvals(X))
        if key is None:
            return value
        return value + self.noise * jax.random.normal(key, shape=())

    def gradient(self, X: jnp.ndarray, key: jax.Array = None) -> jnp.ndarray:
        """Closed-form gradient of the envelope (noise-free)."""
        U, sigma, Vt = jnp.linalg.svd(X, full_matrices=False)
        return (U * self._psi(sigma)) @ Vt

    def unsmoothed_value(self, X: jnp.ndarray) -> jnp.ndarray:
        """The nonsmooth objective, without noise or query counting."""
        singular_values = jnp.linalg.svdvals(X)
        return 0.5 * jnp.sum(singular_values[: self.rank] ** 2)

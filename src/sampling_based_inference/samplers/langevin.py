from collections.abc import Callable

import jax
import jax.numpy as jnp


def langevin_step(
    theta: jax.Array,
    grad_log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    rng_key: jax.Array,
) -> jax.Array:
    """Take one step of the unadjusted Langevin algorithm (ULA).

    Args:
        theta: Current position as a floating-point array.
        grad_log_prob: Gradient of the target log density with respect to theta.
        step_size: Positive Langevin time step.
        rng_key: Fresh JAX random key for this step.

    Returns:
        The next position, with the same shape as theta.
    """
    drift = step_size * grad_log_prob(theta)
    noise = jax.random.normal(rng_key, shape=theta.shape, dtype=theta.dtype)
    return theta + drift + jnp.sqrt(2.0 * step_size) * noise

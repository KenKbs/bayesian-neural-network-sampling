from collections.abc import Callable

import jax
import jax.numpy as jnp


def mh_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Take one random-walk Metropolis–Hastings step.

    Args:
        theta: Current position as a floating-point array.
        log_prob: Target log density returning a scalar at a given position.
        step_size: Standard deviation of the Gaussian proposal noise.
        rng_key: Fresh JAX random key for this step.

    Returns:
        The next position, a scalar boolean indicating acceptance, and the
        proposal's scalar acceptance probability.
    """
    proposal_key, acceptance_key = jax.random.split(rng_key)

    # Sample random noise
    noise = jax.random.normal(proposal_key, shape=theta.shape, dtype=theta.dtype)
    proposal = theta + step_size * noise

    # Get the density ratios
    log_ratio = log_prob(proposal) - log_prob(theta)

    # Get acceptance probability
    log_acceptance_probability = jnp.minimum(0.0, log_ratio)

    # draw a new random vector [0,1) to decide whether to accept or reject the proposal
    u = jax.random.uniform(acceptance_key, dtype=theta.dtype)
    accepted = jnp.log(u) < log_acceptance_probability

    next_theta = jnp.where(accepted, proposal, theta)
    return next_theta, accepted, jnp.exp(log_acceptance_probability)

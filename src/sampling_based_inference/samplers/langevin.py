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
    # theta_next = theta + h * grad_theta log pi(theta) + sqrt(2h)* epsilon | epsilon~N(0,I)
    # Get "informed" step-direction
    drift = step_size * grad_log_prob(theta)

    # Sample guassian standard normal noise
    noise = jax.random.normal(rng_key, shape=theta.shape, dtype=theta.dtype)
    # Return next theta
    return theta + drift + jnp.sqrt(2.0 * step_size) * noise


def run_unadjusted_langevin(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    rng_key: jax.Array,
) -> jax.Array:
    """Run an unadjusted Langevin chain from an initial position.

    Args:
        initial_theta: Starting position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Positive Langevin time step.
        num_steps: Number of Langevin updates to make.
        rng_key: Fresh JAX random key for the chain.

    Returns:
        The initial position followed by each updated position, stacked along
        an axis of length num_steps + 1.
    """
    assert num_steps >= 0, f"num_steps must be non-negative, got {num_steps}"

    grad_log_prob = jax.grad(log_prob) # Get gradients
    theta = initial_theta
    positions = [theta]

    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        theta = langevin_step(theta, grad_log_prob, step_size, step_key)
        positions.append(theta)

    return jnp.stack(positions)

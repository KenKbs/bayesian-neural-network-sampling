from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

from .metropolis_hastings import MHResult, mh_step


def langevin_mean(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
) -> jax.Array:
    """Return the deterministic drift endpoint of a Langevin proposal."""
    return theta + step_size * jax.grad(log_prob)(theta)


def langevin_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    rng_key: jax.Array,
) -> jax.Array:
    """Take one step of the unadjusted Langevin algorithm (ULA).

    Args:
        theta: Current position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Positive Langevin time step.
        rng_key: Fresh JAX random key for this step.

    Returns:
        The next position, with the same shape as theta.
    """
    # theta_next = theta + h * grad_theta log pi(theta) + sqrt(2h)* epsilon
    # epsilon~N(0,I)
    mean = langevin_mean(theta, log_prob, step_size)
    noise = jax.random.normal(rng_key, shape=theta.shape, dtype=theta.dtype)
    return mean + jnp.sqrt(2.0 * step_size) * noise


def langevin_log_q(
    start: jax.Array,
    destination: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
) -> jax.Array:
    """Evaluate the Gaussian Langevin proposal log density at a destination.

    Args:
        start: Position from which the proposal would be drawn.
        destination: Position at which to evaluate the proposal density.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Positive Langevin time step.

    Returns:
        The scalar log proposal density summed over all coordinates.
    """
    # Mean = where would we end up, if we performed langevin without random noise
    mean = langevin_mean(start, log_prob, step_size)

    # Calculate std. deviation, how much random noise does langevin introduce?
    scale = jnp.sqrt(2.0 * step_size)

    # Evaluate log density
    return jnp.sum(norm.logpdf(destination, loc=mean, scale=scale))


def mala_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Take one step of the Metropolis-adjusted Langevin algorithm (MALA).

    Args:
        theta: Current position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Positive Langevin time step.
        rng_key: Fresh JAX random key for this step.

    Returns:
        The next position, acceptance flag, acceptance probability, and proposal.
    """
    proposal_key, acceptance_key = jax.random.split(rng_key)

    # Generate a proposal using Langevin dynamics
    proposal = langevin_step(theta, log_prob, step_size, proposal_key)

    # Evaluate the forward and reverse proposal densities
    log_q_forward = langevin_log_q(theta, proposal, log_prob, step_size)
    log_q_reverse = langevin_log_q(proposal, theta, log_prob, step_size)

    # Apply the general Metropolis-Hastings step
    next_theta, accepted, probability = mh_step(
        theta=theta,
        proposal=proposal,
        log_prob=log_prob,
        acceptance_key=acceptance_key,
        log_q_forward=log_q_forward,
        log_q_reverse=log_q_reverse,
    )
    return next_theta, accepted, probability, proposal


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

    theta = initial_theta
    positions = [theta]

    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        theta = langevin_step(theta, log_prob, step_size, step_key)
        positions.append(theta)

    return jnp.stack(positions)


def run_adjusted_langevin(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    rng_key: jax.Array,
) -> MHResult:
    """Run a Metropolis-adjusted Langevin chain from an initial position.

    Args:
        initial_theta: Starting position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Positive Langevin time step.
        num_steps: Number of proposals to make.
        rng_key: Fresh JAX random key for the chain.

    Returns:
        The positions, acceptance flags, acceptance probabilities, and all
        proposals, including rejected ones. Positions include the initial state.
    """
    assert num_steps >= 0, f"num_steps must be non-negative, got {num_steps}"

    theta = initial_theta
    positions = [theta]
    acceptance_flags = []
    acceptance_probabilities = []
    proposals = []

    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        theta, accepted, probability, proposal = mala_step(
            theta, log_prob, step_size, step_key
        )
        positions.append(theta)
        acceptance_flags.append(accepted)
        acceptance_probabilities.append(probability)
        proposals.append(proposal)

    return MHResult(
        jnp.stack(positions),
        jnp.asarray(acceptance_flags, dtype=jnp.bool_),
        jnp.asarray(acceptance_probabilities),
        jnp.stack(proposals)
        if proposals
        else jnp.empty_like(initial_theta, shape=(0, *initial_theta.shape)),
    )

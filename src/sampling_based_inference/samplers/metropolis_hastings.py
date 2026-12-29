from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp


class MHResult(NamedTuple):
    """Proposal i starts at positions[i] and resolves to positions[i + 1]."""

    positions: jax.Array
    accepted: jax.Array
    acceptance_probabilities: jax.Array
    proposals: jax.Array


def mh_step(
    theta: jax.Array,
    proposal: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    acceptance_key: jax.Array,
    log_q_forward: jax.Array | float = 0.0,
    log_q_reverse: jax.Array | float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply the Metropolis–Hastings correction to a given proposal.

    Args:
        theta: Current position as a floating-point array.
        proposal: Proposed position.
        log_prob: Target log density returning a scalar at a given position.
        acceptance_key: Fresh JAX random key for the acceptance decision.
        log_q_forward: Log proposal density of moving from theta to proposal.
        log_q_reverse: Log proposal density of moving from proposal to theta.

    Returns:
        The next position, a scalar boolean indicating acceptance, and the
        proposal's scalar acceptance probability.
    """
    # Get the density ratios
    log_ratio = log_prob(proposal) - log_prob(theta) + log_q_reverse - log_q_forward
    return metropolis_accept_reject(theta, proposal, log_ratio, acceptance_key)


def random_walk_mh_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Take one random-walk Metropolis–Hastings step.

    Args:
        theta: Current position as a floating-point array.
        log_prob: Target log density returning a scalar at a given position.
        step_size: Standard deviation of the Gaussian proposal noise.
        rng_key: Fresh JAX random key for this step.

    Returns:
        The next position, acceptance flag, acceptance probability, and proposed
        position (also returned when rejected).
    """
    proposal_key, acceptance_key = jax.random.split(rng_key)

    # Sample random noise
    noise = jax.random.normal(proposal_key, shape=theta.shape, dtype=theta.dtype)
    proposal = theta + step_size * noise

    # The proposal is symmetric, so the proposal densities cancel.
    next_theta, accepted, probability = mh_step(
        theta, proposal, log_prob, acceptance_key
    )
    return next_theta, accepted, probability, proposal


def metropolis_accept_reject(
    theta: jax.Array,
    proposal: jax.Array,
    log_ratio: jax.Array,
    acceptance_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the next position, acceptance flag, and acceptance probability."""
    # Get acceptance probability
    log_acceptance_probability = jnp.minimum(0.0, log_ratio)

    # draw a new random vector [0,1) to decide whether to accept or reject the proposal
    u = jax.random.uniform(acceptance_key, dtype=theta.dtype)
    accepted = jnp.log(u) < log_acceptance_probability  # compare on log scale

    next_theta = jnp.where(accepted, proposal, theta)
    return next_theta, accepted, jnp.exp(log_acceptance_probability)


def run_mh(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    rng_key: jax.Array,
) -> MHResult:
    """Run a random-walk Metropolis–Hastings chain from an initial position.

    Args:
        initial_theta: Starting position as a floating-point array.
        log_prob: Target log density returning a scalar at a given position.
        step_size: Standard deviation of the Gaussian proposal noise.
        num_steps: Number of proposals to make.
        rng_key: Fresh JAX random key for the chain.

    Returns:
        A fixed MHResult with positions, decisions, probabilities and proposals. The
        positions include the starting position, so the diagnostics at index i
        describe the transition from positions[i] to positions[i + 1].
    """
    if num_steps < 0:
        raise ValueError("num_steps must be non-negative")

    theta = initial_theta
    positions = [theta]
    proposals = []
    acceptance_flags = []
    acceptance_probabilities = []

    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        theta, accepted, probability, proposal = random_walk_mh_step(
            theta, log_prob, step_size, step_key
        )
        positions.append(theta)
        proposals.append(proposal)
        acceptance_flags.append(accepted)
        acceptance_probabilities.append(probability)

    return MHResult(
        jnp.stack(positions),
        jnp.asarray(acceptance_flags, dtype=jnp.bool_),
        jnp.asarray(acceptance_probabilities),
        jnp.stack(proposals)
        if proposals
        else jnp.empty_like(initial_theta, shape=(0, *initial_theta.shape)),
    )

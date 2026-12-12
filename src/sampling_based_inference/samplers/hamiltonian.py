from collections.abc import Callable

import jax
import jax.numpy as jnp

from .metropolis_hastings import metropolis_accept_reject


def hamiltonian(
    theta: jax.Array,
    momentum: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Compute the total energy for an identity mass matrix.

    Args:
        theta: Current position as a floating-point array.
        momentum: Current momentum with the same shape as theta.
        log_prob: Target log density returning a scalar at a given position.

    Returns:
        The scalar sum of potential energy and kinetic energy.
    """
    potential_energy = -log_prob(theta)
    kinetic_energy = 0.5 * jnp.sum(momentum**2)
    return potential_energy + kinetic_energy


def leapfrog_step(
    theta: jax.Array,
    momentum: jax.Array,
    gradient: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Take one deterministic leapfrog step for an identity mass matrix.
    pass in gradient at current position, so we have a more efficient implementation
    and don't evaluate the same gradient twice for consecutive leapfrog steps.

    Args:
        theta: Current position as a floating-point array.
        momentum: Current momentum with the same shape as theta.
        gradient: Gradient of the target log density at the current position.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Signed integration step size.

    Returns:
        The updated position, momentum, and gradient at the updated position.
        Pass this gradient to the next leapfrog step to reuse it.
    """
    # Take a half step in momentum using the gradient at the current position.
    momentum = momentum + 0.5 * step_size * gradient
    # Take a full step in position using the half-step momentum.
    theta = theta + step_size * momentum
    # Evaluate the gradient at the new position.
    gradient = jax.grad(log_prob)(theta)
    # Finish the momentum step using the gradient at the new position.
    momentum = momentum + 0.5 * step_size * gradient
    return theta, momentum, gradient


def hmc_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_integration_steps: int,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Take one Hamiltonian Monte Carlo step with an identity mass matrix.

    Args:
        theta: Current position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Time step for leapfrog integration.
        num_integration_steps: Positive number of leapfrog steps per proposal.
        rng_key: Fresh JAX random key for this step.

    Returns:
        The next position, acceptance flag, and acceptance probability.
    """
    assert num_integration_steps > 0, (
        f"num_integration_steps must be positive, got {num_integration_steps}"
    )

    momentum_key, acceptance_key = jax.random.split(rng_key)
    momentum = jax.random.normal(momentum_key, shape=theta.shape, dtype=theta.dtype)
    current_energy = hamiltonian(theta, momentum, log_prob)

    # Carry the gradient from each leapfrog step into the next one.
    proposal = theta
    gradient = jax.grad(log_prob)(theta)
    for _ in range(num_integration_steps):
        proposal, momentum, gradient = leapfrog_step(
            proposal, momentum, gradient, log_prob, step_size
        )

    proposed_energy = hamiltonian(proposal, momentum, log_prob)
    log_ratio = current_energy - proposed_energy
    return metropolis_accept_reject(theta, proposal, log_ratio, acceptance_key)


def run_hmc(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    num_integration_steps: int,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run a Hamiltonian Monte Carlo chain from an initial position.

    Args:
        initial_theta: Starting position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Time step for leapfrog integration.
        num_steps: Number of proposals to make.
        num_integration_steps: Positive number of leapfrog steps per proposal.
        rng_key: Fresh JAX random key for the chain.

    Returns:
        The positions, acceptance flags, and acceptance probabilities. The
        positions include the starting position, and each diagnostics array
        contains one value per proposal.
    """
    assert num_steps >= 0, f"num_steps must be non-negative, got {num_steps}"

    theta = initial_theta
    positions = [theta]
    acceptance_flags = []
    acceptance_probabilities = []

    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        theta, accepted, probability = hmc_step(
            theta, log_prob, step_size, num_integration_steps, step_key
        )
        positions.append(theta)
        acceptance_flags.append(accepted)
        acceptance_probabilities.append(probability)

    return (
        jnp.stack(positions),
        jnp.asarray(acceptance_flags, dtype=jnp.bool_),
        jnp.asarray(acceptance_probabilities),
    )

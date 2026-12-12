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
    *,
    record_trajectories: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Take one Hamiltonian Monte Carlo step with an identity mass matrix.

    Args:
        theta: Current position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Time step for leapfrog integration.
        num_integration_steps: Positive number of leapfrog steps per proposal (L)
        rng_key: Fresh JAX random key for this step.
        record_trajectories: Whether to record the proposal's leapfrog positions.

    Returns:
        The next position, acceptance flag, acceptance probability, and trajectory.
        The trajectory includes the starting position and every leapfrog update,
        even if the proposal is rejected. It is None when recording is disabled.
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

    # Initialize trajectory poistions
    trajectory_positions = [theta] if record_trajectories else None

    # Do leapfrog approximation for integration steps
    for _ in range(num_integration_steps):
        proposal, momentum, gradient = leapfrog_step(
            proposal, momentum, gradient, log_prob, step_size
        )
        if trajectory_positions is not None:
            trajectory_positions.append(proposal)

    # Get energy at end of leapfrog approximation
    proposed_energy = hamiltonian(proposal, momentum, log_prob)
    log_ratio = current_energy - proposed_energy

    # Accept or reject the proposal
    next_theta, accepted, probability = metropolis_accept_reject(
        theta, proposal, log_ratio, acceptance_key
    )

    # Record trajectory
    trajectory = (
        jnp.stack(trajectory_positions) if trajectory_positions is not None else None
    )
    return next_theta, accepted, probability, trajectory


def run_hmc(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    num_integration_steps: int,
    rng_key: jax.Array,
    *,
    record_trajectories: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Run a Hamiltonian Monte Carlo chain from an initial position.

    Args:
        initial_theta: Starting position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Time step for leapfrog integration.
        num_steps: Number of proposals to make.
        num_integration_steps: Positive number of leapfrog steps per proposal. (L)
        rng_key: Fresh JAX random key for the chain.
        record_trajectories: Whether to record the leapfrog positions of each proposal.

    Returns:
        The positions, acceptance flags, acceptance probabilities, and trajectories.
        The positions include the starting position, and each diagnostics array
        contains one value per proposal. The trajectories have shape
        (num_steps, num_integration_steps + 1, *initial_theta.shape) when recorded,
        and are None when recording is disabled or num_steps is zero.
    """
    assert num_steps >= 0, f"num_steps must be non-negative, got {num_steps}"

    theta = initial_theta
    positions = [theta]
    acceptance_flags = []
    acceptance_probabilities = []
    recorded_trajectories = []

    # Each iteration = 1 sample
    # Need num_integration_steps(L leapfrog steps) for one sample
    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        theta, accepted, probability, trajectory = hmc_step(
            theta,
            log_prob,
            step_size,
            num_integration_steps,
            step_key,
            record_trajectories=record_trajectories,
        )
        positions.append(theta)
        acceptance_flags.append(accepted)
        acceptance_probabilities.append(probability)
        if trajectory is not None:
            recorded_trajectories.append(trajectory)

    trajectories = jnp.stack(recorded_trajectories) if recorded_trajectories else None

    return (
        jnp.stack(positions),
        jnp.asarray(acceptance_flags, dtype=jnp.bool_),
        jnp.asarray(acceptance_probabilities),
        trajectories,
    )

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .integrators import IntegratorState, leapfrog_step
from .metropolis_hastings import metropolis_accept_reject


class HMCTraceResult(NamedTuple):
    """Chain states and the momentum and path used for each proposal."""

    positions: jax.Array
    accepted: jax.Array
    acceptance_probabilities: jax.Array
    trajectories: jax.Array | None
    initial_momenta: jax.Array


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
    return _hmc_step(
        theta,
        log_prob,
        step_size,
        num_integration_steps,
        rng_key,
        record_trajectories=record_trajectories,
    )[:4]


def _hmc_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_integration_steps: int,
    rng_key: jax.Array,
    *,
    record_trajectories: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array]:
    assert num_integration_steps > 0, (
        f"num_integration_steps must be positive, got {num_integration_steps}"
    )

    # Set RNG
    momentum_key, acceptance_key = jax.random.split(rng_key)

    # Sample momentum get current energy
    momentum = jax.random.normal(momentum_key, shape=theta.shape, dtype=theta.dtype)
    current_energy = hamiltonian(theta, momentum, log_prob)

    # Initialize theta, momentum, gradient
    state = IntegratorState(theta, momentum, jax.grad(log_prob)(theta))

    # Initialize leapfrog trajectory positions
    trajectory_positions = [theta] if record_trajectories else None

    # Do leapfrog approximation for num_integration_steps
    for _ in range(num_integration_steps):
        state = leapfrog_step(state, log_prob, step_size)
        if trajectory_positions is not None:
            trajectory_positions.append(state.theta)

    # Get energy at end of leapfrog approximation
    proposed_energy = hamiltonian(state.theta, state.momentum, log_prob)
    log_ratio = current_energy - proposed_energy

    # Accept or reject the proposal
    next_theta, accepted, probability = metropolis_accept_reject(
        theta, state.theta, log_ratio, acceptance_key
    )

    # Record trajectory
    trajectory = (
        jnp.stack(trajectory_positions) if trajectory_positions is not None else None
    )
    return next_theta, accepted, probability, trajectory, momentum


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
    return _run_hmc(
        initial_theta,
        log_prob,
        step_size,
        num_steps,
        num_integration_steps,
        rng_key,
        record_trajectories=record_trajectories,
        record_momenta=False,
    )[:4]


def run_hmc_with_trace(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    num_integration_steps: int,
    rng_key: jax.Array,
) -> HMCTraceResult:
    """Run HMC and record each initial momentum and leapfrog trajectory."""
    return _run_hmc(
        initial_theta,
        log_prob,
        step_size,
        num_steps,
        num_integration_steps,
        rng_key,
        record_trajectories=True,
        record_momenta=True,
    )


def _run_hmc(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    num_integration_steps: int,
    rng_key: jax.Array,
    *,
    record_trajectories: bool,
    record_momenta: bool,
) -> HMCTraceResult:
    assert num_steps >= 0, f"num_steps must be non-negative, got {num_steps}"

    # Initialization
    theta = initial_theta
    positions = [theta]
    acceptance_flags = []
    acceptance_probabilities = []
    recorded_trajectories = []
    initial_momenta = []

    # Each iteration = 1 sample
    # Need num_integration_steps(L leapfrog steps) for one sample
    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        theta, accepted, probability, trajectory, momentum = _hmc_step(
            theta,
            log_prob,
            step_size,
            num_integration_steps,
            step_key,
            record_trajectories=record_trajectories,
        )  # End of one whole leapfrog approximation (Took L steps)
        # Here we generated one new sample!

        # Bookkeeping: Append Theta, accepted, trajectories
        positions.append(theta)
        acceptance_flags.append(accepted)
        acceptance_probabilities.append(probability)
        if trajectory is not None:
            recorded_trajectories.append(trajectory)
        if record_momenta:
            initial_momenta.append(momentum)

    trajectories = jnp.stack(recorded_trajectories) if recorded_trajectories else None

    return HMCTraceResult(
        jnp.stack(positions),
        jnp.asarray(acceptance_flags, dtype=jnp.bool_),
        jnp.asarray(acceptance_probabilities),
        trajectories,
        jnp.stack(initial_momenta)
        if initial_momenta
        else jnp.empty_like(initial_theta, shape=(0, *initial_theta.shape)),
    )

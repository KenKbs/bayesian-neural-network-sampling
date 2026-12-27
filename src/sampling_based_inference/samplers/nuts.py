from collections import deque  # Like a list, where you can append left/right
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .hamiltonian import hamiltonian
from .integrators import IntegratorState, leapfrog_step


def is_u_turn(left: IntegratorState, right: IntegratorState) -> jax.Array:
    """Check whether a trajectory makes a U-turn with an identity mass matrix.

    A U-turn occurs when either endpoint momentum has a negative dot product
    with the displacement from the left endpoint to the right endpoint.

    Args:
        left: Integrator state at the earlier integration time.
        right: Integrator state at the later integration time.

    Returns:
        A scalar JAX boolean indicating whether either endpoint turns back.
    """
    displacement = right.theta - left.theta
    left_turns_back = jnp.dot(displacement, left.momentum) < 0
    right_turns_back = jnp.dot(displacement, right.momentum) < 0
    return left_turns_back | right_turns_back


class Subtree(NamedTuple):
    """Endpoints, slice-eligible positions, and continuation status of a subtree."""

    left: IntegratorState
    right: IntegratorState
    candidates: list[jax.Array]
    can_continue: bool


def _extend_endpoints(
    left: IntegratorState,
    right: IntegratorState,
    extension: Subtree,
    direction: int,
) -> tuple[IntegratorState, IntegratorState]:
    """Extend one endpoint and return both endpoints in integration-time order.
    See also notes of build_tree function."""
    if direction == -1:
        return extension.left, right
    return left, extension.right


def build_tree(
    state: IntegratorState,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    direction: int,
    depth: int,
    log_slice: jax.Array,
    *,
    max_delta_energy: float = 1000.0,
    trajectory: deque[jax.Array] | None = None,
) -> Subtree:
    """Extend the trajectory by up to 2**depth leapfrog steps.

    Args:
        state: Integrator state at the endpoint to extend.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Positive leapfrog step size.
        direction: Integration direction, -1 for backward or 1 for forward.
        depth: Number of recursive splits above a single leapfrog step.
            Up to 2**depth leapfrog steps are taken, e.g. 8 at depth 3.
        log_slice: Log of the slice threshold for candidate eligibility.
        max_delta_energy: Energy slack beyond the slice cutoff before stopping.
        trajectory: Optional record to extend with every visited position.

    Returns:
        A subtree with endpoints ordered by integration time, all slice-eligible
        positions visited, and whether the trajectory can grow.

    Notes:
        Each subtree is constructed recursively by building two halves.
        Both halves are integrated in the same direction, and the second
        half starts where the first half ends.

        Important distinction:
            - first_half / second_half: describe the order of construction.
            - left / right: describe the order along the trajectory.

        Forward integration (+1):
            start -> [first half] -> [second half]
                      left                       right

        Backward integration (-1):
            [second half] <- [first half] <- start
             left                      right

        Left and right refer to integration time, not spatial coordinates.

        Each subtree has its own endpoints (like a mini-snake), allowing
        us to check for internal U-turns before merging it with the
        global trajectory.
    """
    # Sanity checks
    assert depth >= 0, f"depth must be non-negative, got {depth}"
    assert direction in (-1, 1), (
        f"direction must be -1 (backward) or 1 (forward), got {direction}"
    )

    # Baseline case: perform one Leapfrog step
    if depth == 0:
        next_state = leapfrog_step(state, log_prob, direction * step_size)
        # Optionally log the whole trajectory for plotting
        if trajectory is not None:
            if direction == -1:
                trajectory.appendleft(next_state.theta)
            else:
                trajectory.append(next_state.theta)
        log_joint = -hamiltonian(next_state.theta, next_state.momentum, log_prob)
        finite = jnp.isfinite(log_joint)
        is_valid = bool(finite & (log_slice <= log_joint))
        candidates = [next_state.theta] if is_valid else []
        can_continue = bool(finite & (log_joint > log_slice - max_delta_energy))
        return Subtree(
            left=next_state,
            right=next_state,
            candidates=candidates,
            can_continue=can_continue,
        )

    # Here we have the case depth >= 1 --> so we do recursive splitting
    # we build a first half and a second half of the tree!
    first_half = build_tree(
        state,
        log_prob,
        step_size,
        direction,
        depth - 1,
        log_slice,
        max_delta_energy=max_delta_energy,
        trajectory=trajectory,
    )

    # Stop early if the first half encountered a U-turn
    if not first_half.can_continue:
        return first_half

    # Continue the second half from the endpoint reached after building the first half
    next_state = first_half.left if direction == -1 else first_half.right

    # Build second half of the tree
    second_half = build_tree(
        next_state,
        log_prob,
        step_size,
        direction,
        depth - 1,
        log_slice,
        max_delta_energy=max_delta_energy,
        trajectory=trajectory,
    )
    # Merge both halves, keeping endpoints ordered by
    # integration time, regardless of construction direction.
    left, right = _extend_endpoints(
        first_half.left, first_half.right, second_half, direction
    )

    # Combine all sclice-eligible candidates from both halves
    candidates = first_half.candidates + second_half.candidates

    # Check whether the second half encounterd a U-turn
    # and check whether the combined tree has a U-turn at its endpoints!
    can_continue = second_half.can_continue and not bool(is_u_turn(left, right))
    return Subtree(left, right, candidates, can_continue)


def nuts_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    max_tree_depth: int,
    rng_key: jax.Array,
    *,
    max_delta_energy: float = 1000.0,
    trajectory: deque[jax.Array] | None = None,
) -> jax.Array:
    """Take one naive NUTS step using Hoffman and Gelman's Algorithm 2.

    Args:
        theta: Current position as a floating-point array.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Positive leapfrog step size.
        max_tree_depth: Maximum number of trajectory doublings.
        rng_key: Fresh JAX random key for this step.
        max_delta_energy: Energy slack beyond the slice cutoff before stopping.
        trajectory: Optional empty deque to record the full leapfrog path in
            integration-time order, including the starting position.

    Returns:
        A position drawn uniformly from the eligible candidates, which include
        the starting position.
    """
    assert step_size > 0, f"step_size must be positive, got {step_size}"
    assert max_tree_depth >= 0, (
        f"max_tree_depth must be non-negative, got {max_tree_depth}"
    )

    # Set RNG, sample momentum
    momentum_key, slice_key, direction_key, candidate_key = jax.random.split(rng_key, 4)
    momentum = jax.random.normal(momentum_key, shape=theta.shape, dtype=theta.dtype)

    # sample slice v ~ Uniform(0,1) log_slice in then our slice variable in log-space
    v = jax.random.uniform(
        slice_key,
        minval=jnp.finfo(theta.dtype).tiny,  # ensure never 0, but small value
        maxval=1.0,
        dtype=theta.dtype,
    )

    # log_slice = -H(theta,r) + log (v)
    log_slice = -hamiltonian(theta, momentum, log_prob) + jnp.log(v)

    # initialize state, potential candidates
    state = IntegratorState(theta, momentum, jax.grad(log_prob)(theta))
    left = right = state
    candidates = [theta]
    if trajectory is not None:
        trajectory.append(theta)

    # max_tree_depth = outer stopping criterion, if no u-turn ever get's detected
    for depth in range(max_tree_depth):
        direction_key, expansion_key = jax.random.split(direction_key)

        # Flip a coin to determine direction (expand left or right?)
        if bool(jax.random.bernoulli(expansion_key)):
            direction = -1
            endpoint = left
        else:
            direction = 1
            endpoint = right

        # build/do 2**depth leapfrog steps
        subtree = build_tree(
            endpoint,
            log_prob,
            step_size,
            direction,
            depth,
            log_slice,
            max_delta_energy=max_delta_energy,
            trajectory=trajectory,
        )

        # Discard subtree if internally invalid (u-turn during expansion)
        # A stopping condition inside the new subtree excludes all its candidates.
        if not subtree.can_continue:
            break

        # Combine the new subtree with the existing one
        candidates.extend(subtree.candidates)
        left, right = _extend_endpoints(left, right, subtree, direction)

        # Stop if global U-turn
        if bool(is_u_turn(left, right)):
            break

    # Randomely select a candidate from the set of candidates
    # This is naive implementation, improved by BLACKJax etc.
    candidate_index = int(jax.random.choice(candidate_key, len(candidates)))
    return candidates[candidate_index]


def run_nuts(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    max_tree_depth: int,
    rng_key: jax.Array,
    *,
    max_delta_energy: float = 1000.0,
    record_trajectories: bool = False,
) -> tuple[jax.Array, list[jax.Array] | None]:
    """Run a NUTS chain and optionally record its leapfrog trajectories.

    The chain includes the starting position. Recorded trajectories are returned
    as a list because different transitions can take different numbers of steps.
    """
    assert num_steps >= 0, f"num_steps must be non-negative, got {num_steps}"

    theta = initial_theta
    positions = [theta]
    trajectories = []
    for _ in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        trajectory = deque() if record_trajectories else None
        theta = nuts_step(
            theta,
            log_prob,
            step_size,
            max_tree_depth,
            step_key,
            max_delta_energy=max_delta_energy,
            trajectory=trajectory,
        )
        positions.append(theta)
        if trajectory is not None:
            trajectories.append(jnp.stack(tuple(trajectory)))

    return jnp.stack(positions), trajectories or None

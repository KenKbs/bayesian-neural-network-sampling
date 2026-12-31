from collections import deque  # Like a list, where you can append left/right
from collections.abc import Callable
from itertools import islice
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp

from .hamiltonian import hamiltonian
from .integrators import IntegratorState, leapfrog_step

StopReason = Literal["u_turn", "energy", "max_depth"]
TurnEndpoints = tuple[IntegratorState, IntegratorState]
DEFAULT_MAX_DELTA_ENERGY = 1000.0


class NUTSExpansion(NamedTuple):
    """A doubling from its starting endpoint, in the order visited."""

    direction: int
    path: jax.Array
    merged: bool
    stop_reason: StopReason | None
    turn_endpoints: TurnEndpoints | None = None


class NUTSTraceResult(NamedTuple):
    positions: jax.Array
    expansions: list[list[NUTSExpansion]]
    initial_momenta: jax.Array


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
    stop_reason: StopReason | None = None
    turn_endpoints: TurnEndpoints | None = None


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
    max_delta_energy: float = DEFAULT_MAX_DELTA_ENERGY,
    trajectory: deque[jax.Array] | None = None,
    record_turn: bool = False,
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
        record_turn: Whether to save the endpoints of the first detected U-turn.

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
            stop_reason=None if can_continue else "energy",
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
        record_turn=record_turn,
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
        record_turn=record_turn,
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
    if not second_half.can_continue:
        return Subtree(
            left,
            right,
            candidates,
            False,
            second_half.stop_reason,
            second_half.turn_endpoints,
        )
    turns = bool(is_u_turn(left, right))
    return Subtree(
        left,
        right,
        candidates,
        not turns,
        "u_turn" if turns else None,
        (left, right) if turns and record_turn else None,
    )


def nuts_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    max_tree_depth: int,
    rng_key: jax.Array,
    *,
    max_delta_energy: float = DEFAULT_MAX_DELTA_ENERGY,
    trajectory: deque[jax.Array] | None = None,
    expansions: list[NUTSExpansion] | None = None,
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
        expansions: Optional list to record doublings in construction order.

    Returns:
        A position drawn uniformly from the eligible candidates, which include
        the starting position.
    """
    position, _ = _nuts_step(
        theta,
        log_prob,
        step_size,
        max_tree_depth,
        rng_key,
        max_delta_energy=max_delta_energy,
        trajectory=trajectory,
        expansions=expansions,
    )
    return position


def _nuts_step(
    theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    max_tree_depth: int,
    rng_key: jax.Array,
    *,
    max_delta_energy: float,
    trajectory: deque[jax.Array] | None,
    expansions: list[NUTSExpansion] | None,
) -> tuple[jax.Array, jax.Array]:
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
    if expansions is not None and trajectory is None:
        trajectory = deque()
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
        previous_count = len(trajectory) if trajectory is not None else 0
        subtree = build_tree(
            endpoint,
            log_prob,
            step_size,
            direction,
            depth,
            log_slice,
            max_delta_energy=max_delta_energy,
            trajectory=trajectory,
            record_turn=expansions is not None,
        )

        # A stop inside the new subtree excludes all of its candidates.
        stop_reason = subtree.stop_reason
        turn_endpoints = subtree.turn_endpoints
        if subtree.can_continue:
            candidates.extend(subtree.candidates)
            left, right = _extend_endpoints(left, right, subtree, direction)
            if bool(is_u_turn(left, right)):
                stop_reason = "u_turn"
                if expansions is not None:
                    turn_endpoints = (left, right)
        if stop_reason is None and depth + 1 == max_tree_depth:
            stop_reason = "max_depth"

        if expansions is not None:
            assert trajectory is not None
            newest_first = reversed(trajectory) if direction == 1 else iter(trajectory)
            visited = tuple(islice(newest_first, len(trajectory) - previous_count))
            path = jnp.stack((endpoint.theta, *reversed(visited)))
            expansions.append(
                NUTSExpansion(
                    direction, path, subtree.can_continue, stop_reason, turn_endpoints
                )
            )
        if stop_reason is not None:
            break

    # Randomely select a candidate from the set of candidates
    # This is naive implementation, improved by BLACKJax etc.
    candidate_index = int(jax.random.choice(candidate_key, len(candidates)))
    return candidates[candidate_index], momentum


def run_nuts(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    max_tree_depth: int,
    rng_key: jax.Array,
    *,
    max_delta_energy: float = DEFAULT_MAX_DELTA_ENERGY,
    record_trajectories: bool = False,
) -> tuple[jax.Array, list[jax.Array] | None]:
    """Run a NUTS chain and optionally record its leapfrog trajectories.

    The chain includes the starting position. Recorded trajectories are returned
    as a list because different transitions can take different numbers of steps.
    """
    result, trajectories, _ = _run_nuts(
        initial_theta,
        log_prob,
        step_size,
        num_steps,
        max_tree_depth,
        rng_key,
        max_delta_energy=max_delta_energy,
        record_trajectories=record_trajectories,
    )
    return result.positions, trajectories


def run_nuts_with_trace(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    max_tree_depth: int,
    rng_key: jax.Array,
    *,
    trace_steps: int,
    max_delta_energy: float = DEFAULT_MAX_DELTA_ENERGY,
) -> NUTSTraceResult:
    """Record momentum and doublings for the first trace_steps transitions."""
    result, _, _ = _run_nuts(
        initial_theta,
        log_prob,
        step_size,
        num_steps,
        max_tree_depth,
        rng_key,
        max_delta_energy=max_delta_energy,
        trace_steps=trace_steps,
    )
    return result


def run_nuts_with_cost(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    max_tree_depth: int,
    rng_key: jax.Array,
    *,
    num_steps: int | None = None,
    budget: int | None = None,
    trace_steps: int = 0,
    max_delta_energy: float = DEFAULT_MAX_DELTA_ENERGY,
) -> tuple[NUTSTraceResult, int]:
    """Return the chain, optional detailed trace, and total leapfrog steps.

    With a budget, retain the transition that reaches or exceeds it.
    """
    if budget is not None:
        if num_steps is not None:
            raise ValueError("Specify either num_steps or budget.")
        if budget < 1 or max_tree_depth < 1:
            raise ValueError("Budget mode requires a positive budget and tree depth.")
        # A positive tree depth guarantees at least one leapfrog step per transition.
        num_steps = budget
    elif num_steps is None:
        raise ValueError("Specify either num_steps or budget.")

    result, _, budget_used = _run_nuts(
        initial_theta,
        log_prob,
        step_size,
        num_steps,
        max_tree_depth,
        rng_key,
        max_delta_energy=max_delta_energy,
        trace_steps=trace_steps,
        measure_cost=True,
        budget=budget,
    )
    return result, budget_used


def _run_nuts(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    num_steps: int,
    max_tree_depth: int,
    rng_key: jax.Array,
    *,
    max_delta_energy: float,
    record_trajectories: bool = False,
    trace_steps: int = 0,
    measure_cost: bool = False,
    budget: int | None = None,
) -> tuple[NUTSTraceResult, list[jax.Array] | None, int]:
    assert num_steps >= 0, f"num_steps must be non-negative, got {num_steps}"
    assert trace_steps >= 0, f"trace_steps must be non-negative, got {trace_steps}"

    theta = initial_theta
    positions = [theta]
    trajectories = []
    recorded_expansions = []
    initial_momenta = []
    budget_used = 0
    for i in range(num_steps):
        rng_key, step_key = jax.random.split(rng_key)
        trajectory = deque() if record_trajectories or measure_cost else None
        expansions = [] if i < trace_steps else None
        theta, momentum = _nuts_step(
            theta,
            log_prob,
            step_size,
            max_tree_depth,
            step_key,
            max_delta_energy=max_delta_energy,
            trajectory=trajectory,
            expansions=expansions,
        )
        positions.append(theta)
        if trajectory is not None:
            if record_trajectories:
                trajectories.append(jnp.stack(tuple(trajectory)))
            if measure_cost:
                budget_used += len(trajectory) - 1
        if expansions is not None:
            recorded_expansions.append(expansions)
            initial_momenta.append(momentum)
        if budget is not None and budget_used >= budget:
            break

    result = NUTSTraceResult(
        jnp.stack(positions),
        recorded_expansions,
        jnp.stack(initial_momenta)
        if initial_momenta
        else jnp.empty_like(initial_theta, shape=(0, *initial_theta.shape)),
    )
    return result, trajectories or None, budget_used

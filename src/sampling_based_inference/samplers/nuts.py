from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .integrators import IntegratorState


def is_u_turn(
    theta_left: jax.Array,
    theta_right: jax.Array,
    momentum_left: jax.Array,
    momentum_right: jax.Array,
) -> jax.Array:
    """Check whether a trajectory makes a U-turn with an identity mass matrix.

    A U-turn occurs when either endpoint momentum has a negative dot product
    with the displacement from the left endpoint to the right endpoint.

    Args:
        theta_left: Position vector at the earlier integration time.
        theta_right: Position vector at the later integration time.
        momentum_left: Momentum vector at the left endpoint.
        momentum_right: Momentum vector at the right endpoint.

    Returns:
        A scalar JAX boolean indicating whether either endpoint turns back.
    """
    displacement = theta_right - theta_left
    left_turns_back = jnp.dot(displacement, momentum_left) < 0
    right_turns_back = jnp.dot(displacement, momentum_right) < 0
    return left_turns_back | right_turns_back


class Subtree(NamedTuple):
    """Endpoints, candidate, and continuation status of a NUTS subtree."""

    left: IntegratorState
    right: IntegratorState
    candidate_theta: jax.Array | None
    num_valid: int
    can_continue: bool


def build_tree(
    start: IntegratorState,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    direction: int,
    depth: int,
    log_slice: jax.Array,
) -> Subtree:
    """Build a NUTS subtree from a starting integrator state."""
    pass


def nuts_step():
    pass

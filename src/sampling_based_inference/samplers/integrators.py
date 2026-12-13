from collections.abc import Callable
from typing import NamedTuple

import jax


class IntegratorState(NamedTuple):
    """Position, momentum, and cached log-density gradient at one point."""

    theta: jax.Array
    momentum: jax.Array
    gradient: jax.Array


def leapfrog_step(
    state: IntegratorState,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
) -> IntegratorState:
    """Take one deterministic leapfrog step for an identity mass matrix.

    Args:
        state: Current position, momentum, and log-density gradient.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Signed integration step size.

    Returns:
        The updated state, including the gradient to reuse in the next step.
    """
    # Take a half step in momentum using the gradient at the current position.
    momentum = state.momentum + 0.5 * step_size * state.gradient

    # Take a full step in position using the half-step momentum.
    theta = state.theta + step_size * momentum

    # Evaluate the gradient at the new position.
    gradient = jax.grad(log_prob)(theta)

    # Finish the momentum step using the gradient at the new position.
    momentum = momentum + 0.5 * step_size * gradient

    return IntegratorState(theta, momentum, gradient)

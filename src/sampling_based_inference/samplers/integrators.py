from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp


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


_MINIMAL_NORM_LAMBDA = 0.1931833275037836
MINIMAL_NORM_WEIGHTS = (
    _MINIMAL_NORM_LAMBDA,
    0.5,
    1.0 - 2.0 * _MINIMAL_NORM_LAMBDA,
    0.5,
    _MINIMAL_NORM_LAMBDA,
)
MINIMAL_NORM_SUBSTEPS = ("momentum", "position", "momentum", "position", "momentum")


class MicrocanonicalState(NamedTuple):
    """Position, unit direction, and cached log density and its gradient."""

    theta: jax.Array
    direction: jax.Array
    log_density: jax.Array
    gradient: jax.Array


def normalize_direction(vector: jax.Array) -> jax.Array:
    """Normalize a nonzero vector without squaring its original magnitude."""
    scaled = vector / jnp.max(jnp.abs(vector))
    return scaled / jnp.linalg.norm(scaled)


def _log_norm(vector: jax.Array) -> jax.Array:
    scale = jnp.max(jnp.abs(vector))
    scaled = vector / scale
    return jnp.log(scale) + jnp.log(jnp.linalg.norm(scaled))


def _microcanonical_momentum_update(
    direction: jax.Array, gradient: jax.Array, duration: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Advance the direction at fixed position and return the log denominator."""
    gradient_scale = jnp.max(jnp.abs(gradient))

    def rotate() -> tuple[jax.Array, jax.Array]:
        scaled_gradient = gradient / gradient_scale
        gradient_norm = jnp.linalg.norm(scaled_gradient)
        axis = scaled_gradient / gradient_norm
        delta = (duration / (direction.size - 1) * gradient_scale) * gradient_norm
        cosine = jnp.clip(jnp.dot(axis, direction), -1.0, 1.0)
        sign = jnp.where(cosine >= 0.0, 1.0, -1.0)

        # Project the difference from the nearer pole to preserve small angles.
        offset = direction - sign * axis
        perpendicular = offset - jnp.dot(offset, axis) * axis

        def noncollinear() -> tuple[jax.Array, jax.Array]:
            log_plus = _log_norm(direction + axis)
            log_minus = _log_norm(direction - axis)
            angle = log_plus - log_minus + delta
            decay = jnp.exp(-jnp.abs(angle))
            sech = 2.0 * decay / (1.0 + decay**2)
            updated = jnp.tanh(angle) * axis + sech * normalize_direction(perpendicular)

            def small_log_denominator() -> jax.Array:
                change = 2.0 * jnp.sinh(delta / 2.0) ** 2 + cosine * jnp.sinh(delta)
                return jnp.log1p(change)

            def large_log_denominator() -> jax.Array:
                # Squared distances to the poles give weights proportional to 1 ± c.
                plus, minus = 2.0 * log_plus, 2.0 * log_minus
                return jnp.logaddexp(plus + delta, minus - delta) - jnp.logaddexp(
                    plus, minus
                )

            log_denominator = jax.lax.cond(
                jnp.abs(delta) <= 1.0, small_log_denominator, large_log_denominator
            )
            return normalize_direction(updated), log_denominator

        return jax.lax.cond(
            jnp.any(perpendicular != 0.0),
            noncollinear,
            lambda: (direction, sign * delta),
        )

    return jax.lax.cond(
        (gradient_scale == 0.0) | (duration == 0.0),
        lambda: (direction, jnp.zeros_like(gradient_scale)),
        rotate,
    )


def minimal_norm_step(
    state: MicrocanonicalState,
    value_and_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    substep_sizes: jax.Array,
) -> tuple[tuple[MicrocanonicalState, ...], jax.Array]:
    """Take a V–T–V–T–V step, returning six checkpoints and three log denominators."""

    def momentum_update(
        current: MicrocanonicalState, duration: jax.Array
    ) -> tuple[MicrocanonicalState, jax.Array]:
        direction, log_denominator = _microcanonical_momentum_update(
            current.direction, current.gradient, duration
        )
        return current._replace(direction=direction), log_denominator

    def position_update(
        current: MicrocanonicalState, duration: jax.Array
    ) -> MicrocanonicalState:
        theta = current.theta + duration * current.direction
        log_density, gradient = value_and_grad(theta)
        return MicrocanonicalState(theta, current.direction, log_density, gradient)

    first, first_log_denominator = momentum_update(state, substep_sizes[0])
    second = position_update(first, substep_sizes[1])
    third, third_log_denominator = momentum_update(second, substep_sizes[2])
    fourth = position_update(third, substep_sizes[3])
    fifth, fifth_log_denominator = momentum_update(fourth, substep_sizes[4])
    return (state, first, second, third, fourth, fifth), jnp.stack(
        (first_log_denominator, third_log_denominator, fifth_log_denominator)
    )

"""Unadjusted microcanonical samplers with optional substep recording."""

import math
from collections.abc import Callable
from enum import IntEnum
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .integrators import (
    MINIMAL_NORM_SUBSTEPS,
    MINIMAL_NORM_WEIGHTS,
    MicrocanonicalState,
    minimal_norm_step,
    normalize_direction,
)

DEFAULT_STEP_SIZE = 0.1
DEFAULT_BOUNCE_INTERVAL = 10
DEFAULT_DECOHERENCE_LENGTH = 1.0


class MomentumRefresh(IntEnum):
    NONE = 0
    FULL_BOUNCE = 1
    PARTIAL_REFRESHMENT = 2


class MicrocanonicalTrace(NamedTuple):
    """Chronological checkpoints and the refresh following each integration step.

    Checkpoint zero is the iteration start. The next five checkpoints follow the
    five substeps. A refresh occurs at the last checkpoint's position and takes
    its direction to final_directions. A missing refresh has zero noise.
    """

    iterations: jax.Array
    gradient_evaluations: jax.Array
    substep_types: tuple[str, ...]
    substep_sizes: jax.Array
    substep_positions: jax.Array
    substep_directions: jax.Array
    potential_gradients: jax.Array
    final_directions: jax.Array
    refresh_types: jax.Array
    refresh_noise: jax.Array
    refresh_direction_scale: jax.Array
    refresh_noise_scale: jax.Array
    log_denominators: jax.Array
    energy_errors: jax.Array


class MicrocanonicalResult(NamedTuple):
    """Chain including the start, optional trace, and gradient count including init."""

    positions: jax.Array
    trace: MicrocanonicalTrace | None
    gradient_evaluations: int


def run_mchmc(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    num_steps: int,
    rng_key: jax.Array,
    *,
    step_size: float = DEFAULT_STEP_SIZE,
    bounce_interval: int = DEFAULT_BOUNCE_INTERVAL,
    record_trajectories: bool = False,
) -> MicrocanonicalResult:
    """Run MCHMC with a full direction refresh every bounce_interval draws."""
    if (
        isinstance(bounce_interval, bool)
        or not isinstance(bounce_interval, Integral)
        or bounce_interval < 1
    ):
        raise ValueError("bounce_interval must be a positive integer.")
    return _run_microcanonical(
        initial_theta,
        log_prob,
        num_steps,
        rng_key,
        step_size,
        bounce_interval,
        None,
        record_trajectories=record_trajectories,
    )


def run_mclmc(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    num_steps: int,
    rng_key: jax.Array,
    *,
    step_size: float = DEFAULT_STEP_SIZE,
    decoherence_length: float = DEFAULT_DECOHERENCE_LENGTH,
    record_trajectories: bool = False,
) -> MicrocanonicalResult:
    """Run MCLMC with a partial direction refresh after every draw."""
    if not math.isfinite(decoherence_length) or decoherence_length <= 0.0:
        raise ValueError("decoherence_length must be positive and finite.")
    return _run_microcanonical(
        initial_theta,
        log_prob,
        num_steps,
        rng_key,
        step_size,
        1,
        decoherence_length,
        record_trajectories=record_trajectories,
    )


def _run_microcanonical(
    initial_theta: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    num_steps: int,
    rng_key: jax.Array,
    step_size: float,
    refresh_interval: int,
    decoherence_length: float | None,
    *,
    record_trajectories: bool,
) -> MicrocanonicalResult:
    initial_theta = jnp.asarray(initial_theta)
    if (
        initial_theta.ndim != 1
        or initial_theta.size < 2
        or not jnp.issubdtype(initial_theta.dtype, jnp.floating)
    ):
        raise ValueError("initial_theta must be a floating-point vector with d >= 2.")
    if not bool(jnp.all(jnp.isfinite(initial_theta))):
        raise ValueError("initial_theta must contain finite values.")
    if (
        isinstance(num_steps, bool)
        or not isinstance(num_steps, Integral)
        or num_steps < 0
    ):
        raise ValueError("num_steps must be a non-negative integer.")
    if not math.isfinite(step_size) or step_size <= 0.0:
        raise ValueError("step_size must be positive and finite.")
    if num_steps == 0:
        return MicrocanonicalResult(initial_theta[None, :], None, 0)

    dimension = initial_theta.size
    dtype = initial_theta.dtype
    if decoherence_length is None:
        refresh_type = MomentumRefresh.FULL_BOUNCE
        direction_scale, noise_scale = 0.0, 1.0
    else:
        refresh_type = MomentumRefresh.PARTIAL_REFRESHMENT
        ratio = step_size / decoherence_length
        # Scale u + nu*z by exp(-eps/L) before normalizing.
        direction_scale = math.exp(-ratio)
        noise_scale = math.sqrt(-math.expm1(-2.0 * ratio) / dimension)
    refresh_interval = min(refresh_interval, num_steps + 1)
    direction_scale = jnp.asarray(direction_scale, dtype=dtype)
    noise_scale = jnp.asarray(noise_scale, dtype=dtype)

    value_and_grad = jax.value_and_grad(log_prob)
    rng_key, initial_key = jax.random.split(rng_key)
    initial_direction = normalize_direction(
        jax.random.normal(initial_key, initial_theta.shape, dtype=dtype)
    )
    log_density, gradient = value_and_grad(initial_theta)
    if not bool(
        jnp.isfinite(log_density)
        & jnp.isfinite(gradient).all()
        & jnp.isfinite(initial_direction).all()
    ):
        raise FloatingPointError("Non-finite microcanonical state at iteration 0.")
    initial_state = MicrocanonicalState(
        initial_theta, initial_direction, log_density, gradient
    )
    substep_sizes = step_size * jnp.asarray(MINIMAL_NORM_WEIGHTS, dtype=dtype)
    iterations = jnp.arange(1, num_steps + 1)

    def draw(carry, iteration):
        state, key = carry
        key, refresh_key = jax.random.split(key)
        checkpoints, log_denominators = minimal_norm_step(
            state, value_and_grad, substep_sizes
        )
        endpoint = checkpoints[-1]
        should_refresh = iteration % refresh_interval == 0

        def refresh():
            noise = jax.random.normal(
                refresh_key, endpoint.direction.shape, dtype=dtype
            )
            direction = normalize_direction(
                direction_scale * endpoint.direction + noise_scale * noise
            )
            return direction, noise

        direction, noise = jax.lax.cond(
            should_refresh,
            refresh,
            lambda: (endpoint.direction, jnp.zeros_like(endpoint.direction)),
        )
        next_state = endpoint._replace(direction=direction)
        path = jax.tree.map(lambda *values: jnp.stack(values), *checkpoints)
        energy_error = (
            state.log_density
            - endpoint.log_density
            + (dimension - 1) * log_denominators.sum()
        )
        finite = (
            jnp.isfinite(path.theta).all()
            & jnp.isfinite(path.direction).all()
            & jnp.isfinite(path.log_density).all()
            & jnp.isfinite(path.gradient).all()
            & jnp.isfinite(direction).all()
            & jnp.isfinite(energy_error)
        )
        trace = (
            dict(
                substep_positions=path.theta,
                substep_directions=path.direction,
                potential_gradients=-path.gradient,
                final_directions=direction,
                refresh_types=jnp.where(
                    should_refresh, int(refresh_type), int(MomentumRefresh.NONE)
                ),
                refresh_noise=noise,
                log_denominators=log_denominators,
                energy_errors=energy_error,
            )
            if record_trajectories
            else None
        )
        return (next_state, key), (endpoint.theta, finite, trace)

    _, (draws, finite, records) = jax.lax.scan(
        draw, (initial_state, rng_key), iterations
    )
    if not bool(finite.all()):
        iteration = int(jnp.argmax(~finite)) + 1
        raise FloatingPointError(
            f"Non-finite microcanonical state at iteration {iteration}."
        )
    trace = (
        MicrocanonicalTrace(
            iterations=iterations,
            gradient_evaluations=jnp.full_like(iterations, 2),
            substep_types=MINIMAL_NORM_SUBSTEPS,
            substep_sizes=substep_sizes,
            refresh_direction_scale=direction_scale,
            refresh_noise_scale=noise_scale,
            **records,
        )
        if records is not None
        else None
    )
    positions = jnp.concatenate((initial_theta[None, :], draws), axis=0)
    return MicrocanonicalResult(positions, trace, 1 + 2 * num_steps)

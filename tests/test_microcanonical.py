import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sampling_based_inference.samplers.integrators import (
    MINIMAL_NORM_WEIGHTS,
    MicrocanonicalState,
    _microcanonical_momentum_update,
    minimal_norm_step,
    normalize_direction,
)
from sampling_based_inference.samplers.microcanonical import (
    MomentumRefresh,
    run_mchmc,
    run_mclmc,
)


def gaussian(theta):
    return -0.5 * jnp.dot(theta, theta)


@pytest.mark.parametrize("duration", [-0.3, 0.4])
def test_momentum_update_matches_the_analytical_solution(duration):
    direction = jnp.array([0.6, 0.8, 0.0])
    gradient = jnp.array([1.0, -2.0, 3.0])
    axis = np.asarray(gradient) / np.linalg.norm(gradient)
    delta = duration * np.linalg.norm(gradient) / (direction.size - 1)
    cosine = np.dot(axis, direction)
    denominator = np.cosh(delta) + cosine * np.sinh(delta)
    expected = (
        direction + (np.sinh(delta) + cosine * (np.cosh(delta) - 1.0)) * axis
    ) / denominator

    updated, log_denominator = _microcanonical_momentum_update(
        direction, gradient, jnp.asarray(duration, dtype=direction.dtype)
    )
    np.testing.assert_allclose(updated, expected, atol=2e-7)
    np.testing.assert_allclose(log_denominator, np.log(denominator), atol=2e-7)


def test_momentum_update_handles_zero_gradient_and_large_steps_near_poles():
    axis = jnp.array([1.0, 0.0])
    step_size = jnp.array(1e-18)
    large_gradient = jnp.array([3e20, 0.0])
    for direction, expected_log in ((axis, 300.0), (-axis, -300.0)):
        updated, log_denominator = _microcanonical_momentum_update(
            direction, large_gradient, step_size
        )
        np.testing.assert_array_equal(updated, direction)
        np.testing.assert_allclose(log_denominator, expected_log, rtol=2e-7)
        updated, log_denominator = _microcanonical_momentum_update(
            direction, jnp.zeros_like(large_gradient), step_size
        )
        np.testing.assert_array_equal(updated, direction)
        assert log_denominator == 0.0

    updated, log_denominator = _microcanonical_momentum_update(
        jnp.array([-1.0, 1e-6]), large_gradient, step_size
    )
    np.testing.assert_allclose(updated, axis, atol=2e-7)
    np.testing.assert_allclose(log_denominator, 300.0 + 2.0 * np.log(0.5e-6), atol=5e-5)
    assert np.isclose(np.linalg.norm(updated), 1.0)


def test_minimal_norm_step_is_reversible_and_accounts_for_energy_at_a_pole():
    theta, direction = jnp.array([-1.0, 0.3, 0.5]), jnp.array([0.6, 0.8, 0.0])
    sizes = 0.2 * jnp.asarray(MINIMAL_NORM_WEIGHTS)
    value_and_grad = jax.value_and_grad(gaussian)
    initial = MicrocanonicalState(theta, direction, *value_and_grad(theta))
    forward, _ = minimal_norm_step(initial, value_and_grad, sizes)
    backward, _ = minimal_norm_step(forward[-1], value_and_grad, -sizes)
    np.testing.assert_allclose(backward[-1].theta, theta, atol=2e-7)
    np.testing.assert_allclose(backward[-1].direction, direction, atol=2e-7)

    def linear(theta):
        return 2.0 * theta[0]

    value_and_grad = jax.value_and_grad(linear)
    initial = MicrocanonicalState(
        theta, jnp.array([1.0, 0.0, 0.0]), *value_and_grad(theta)
    )
    states, log_denominators = minimal_norm_step(initial, value_and_grad, sizes)
    np.testing.assert_allclose(log_denominators, sizes[jnp.array([0, 2, 4])], atol=2e-7)
    energy_error = (
        initial.log_density - states[-1].log_density + 2 * log_denominators.sum()
    )
    np.testing.assert_allclose(energy_error, 0.0, atol=2e-7)


@pytest.mark.parametrize("run", [run_mchmc, run_mclmc])
def test_trace_reuses_the_chain_and_two_new_gradients_per_draw(run):
    evaluated = []

    def counted_gaussian(theta):
        jax.debug.callback(evaluated.append, theta, ordered=True)
        return gaussian(theta)

    initial = jnp.array([-2.0, 0.5])
    args = (initial, counted_gaussian, 12, jax.random.key(42))
    unrecorded = run(*args)
    unrecorded_evaluations = np.asarray(evaluated)
    evaluated.clear()
    recorded = run(*args, record_trajectories=True)
    trace = recorded.trace
    assert unrecorded.trace is None
    assert trace is not None
    assert recorded.gradient_evaluations == unrecorded.gradient_evaluations == 25
    np.testing.assert_array_equal(recorded.positions, unrecorded.positions)
    assert trace.substep_types == (
        "momentum",
        "position",
        "momentum",
        "position",
        "momentum",
    )
    np.testing.assert_array_equal(trace.iterations, np.arange(1, 13))
    np.testing.assert_array_equal(trace.gradient_evaluations, np.full(12, 2))
    positions = np.asarray(trace.substep_positions)
    directions = np.asarray(trace.substep_directions)
    np.testing.assert_array_equal(positions[:, 0], recorded.positions[:-1])
    np.testing.assert_array_equal(positions[:, -1], recorded.positions[1:])
    np.testing.assert_array_equal(positions[:, [0, 2, 4]], positions[:, [1, 3, 5]])
    np.testing.assert_array_equal(directions[:, [1, 3]], directions[:, [2, 4]])
    np.testing.assert_array_equal(directions[1:, 0], trace.final_directions[:-1])
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1.0, atol=2e-7)
    np.testing.assert_array_equal(trace.potential_gradients, positions)
    expected_evaluations = np.vstack((initial, positions[:, [2, 4]].reshape(-1, 2)))
    np.testing.assert_array_equal(evaluated, expected_evaluations)
    np.testing.assert_array_equal(unrecorded_evaluations, expected_evaluations)

    potential = 0.5 * np.sum(positions[:, [0, -1]] ** 2, axis=-1)
    assert trace.log_denominators.shape == (12, 3)
    np.testing.assert_allclose(
        trace.energy_errors,
        potential[:, 1]
        - potential[:, 0]
        + np.asarray(trace.log_denominators).sum(axis=1),
        atol=7e-7,
    )


@pytest.mark.parametrize(
    ("interval", "bounces"), [(1, [1, 2, 3, 4]), (2, [2, 4]), (5, [])]
)
def test_full_bounce_follows_completed_steps(interval, bounces):
    result = run_mchmc(
        jnp.array([-1.0, 1.0]),
        gaussian,
        4,
        jax.random.key(10),
        bounce_interval=interval,
        record_trajectories=True,
    )
    trace = result.trace
    bounced = np.asarray(trace.refresh_types) == MomentumRefresh.FULL_BOUNCE
    np.testing.assert_array_equal(trace.iterations[bounced], bounces)
    np.testing.assert_array_equal(trace.refresh_types[~bounced], MomentumRefresh.NONE)
    np.testing.assert_array_equal(trace.refresh_noise[~bounced], 0.0)
    np.testing.assert_array_equal(
        trace.final_directions[~bounced], trace.substep_directions[~bounced, -1]
    )
    np.testing.assert_allclose(
        jax.vmap(normalize_direction)(trace.refresh_noise[bounced]),
        trace.final_directions[bounced],
        atol=2e-7,
    )


def test_partial_refresh_records_the_noise_and_scales_used():
    result = run_mclmc(
        jnp.array([-1.0, 1.0]),
        gaussian,
        4,
        jax.random.key(10),
        step_size=0.2,
        decoherence_length=0.8,
        record_trajectories=True,
    )
    trace = result.trace
    np.testing.assert_array_equal(
        trace.refresh_types, MomentumRefresh.PARTIAL_REFRESHMENT
    )
    before = trace.substep_directions[:, -1]
    replay = jax.jit(
        jax.vmap(
            lambda direction, noise: normalize_direction(
                trace.refresh_direction_scale * direction
                + trace.refresh_noise_scale * noise
            )
        )
    )(before, trace.refresh_noise)
    np.testing.assert_array_equal(replay, trace.final_directions)
    noise = np.asarray(trace.refresh_noise)
    unscaled = before + np.sqrt(np.expm1(2.0 * 0.2 / 0.8) / 2.0) * noise
    np.testing.assert_allclose(
        trace.final_directions,
        unscaled / np.linalg.norm(unscaled, axis=1, keepdims=True),
        atol=2e-7,
    )


@pytest.mark.parametrize("run", [run_mchmc, run_mclmc])
def test_zero_draws_skip_target_evaluation(run):
    def unused_target(theta):
        pytest.fail("The target was evaluated for a zero-draw run.")

    initial = jnp.array([-1.0, 1.0])
    positions, trace, count = run(
        initial, unused_target, 0, jax.random.key(1), record_trajectories=True
    )
    np.testing.assert_array_equal(positions, initial[None, :])
    assert trace is None and count == 0


def test_reports_first_nonfinite_iteration():
    def isolated_support(theta):
        return jnp.where(jnp.any(theta != 0.0), -jnp.inf, 0.0)

    with pytest.raises(FloatingPointError, match="iteration 1"):
        run_mclmc(jnp.zeros(2), isolated_support, 4, jax.random.key(0))

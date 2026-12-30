from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from matplotlib.path import Path as MarkerPath

from sampling_based_inference.samplers import nuts
from sampling_based_inference.samplers.hamiltonian import run_hmc, run_hmc_with_trace
from sampling_based_inference.samplers.integrators import IntegratorState
from sampling_based_inference.samplers.langevin import (
    langevin_step,
    run_adjusted_langevin,
)
from sampling_based_inference.samplers.metropolis_hastings import MHResult
from sampling_based_inference.samplers.nuts import (
    NUTSExpansion,
    run_nuts,
    run_nuts_with_trace,
)
from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.transition_animation import (
    FrameLayout,
    TransitionFrame,
    _draw_hmc,
    _draw_mala,
    _draw_nuts,
    _draw_ula,
    hmc_frames,
    nuts_frames,
    plot_transition_frame,
    transition_frames,
)
from sampling_based_inference.visualization import (
    evaluate_target_grid,
    plot_sampler_summary,
)


def _layout(marginals=True):
    grid = evaluate_target_grid(
        banana_log_prob, np.linspace(-6, 6, 41), np.linspace(-6, 6, 41)
    )
    return FrameLayout(grid, (-5.5, 5.5), (-4.5, 3.0), marginals, 0.65)


def test_mala_records_the_exact_proposal_even_on_rejection():
    initial = jnp.array([-2.0, -0.5])
    key = jax.random.key(42)
    empty = run_adjusted_langevin(initial, banana_log_prob, 0.1, 0, key)
    assert [field.shape for field in empty] == [(1, 2), (0,), (0,), (0, 2)]

    result = run_adjusted_langevin(initial, banana_log_prob, 0.1, 6, key)
    assert result.accepted.any() and (~result.accepted).any()
    for i, accepted in enumerate(result.accepted):
        key, step_key = jax.random.split(key)
        proposal_key, _ = jax.random.split(step_key)
        proposal = langevin_step(
            result.positions[i], banana_log_prob, 0.1, proposal_key
        )
        np.testing.assert_array_equal(result.proposals[i], proposal)
        expected = proposal if accepted else result.positions[i]
        np.testing.assert_array_equal(result.positions[i + 1], expected)


def test_nuts_doublings_reconstruct_the_recorded_path_in_both_directions(monkeypatch):
    arguments = (
        jnp.array([-2.0, -0.5]),
        banana_log_prob,
        0.1,
        8,
        6,
        jax.random.key(42),
    )
    expected, paths = run_nuts(*arguments, record_trajectories=True)
    original_is_u_turn = nuts.is_u_turn
    detected_turns = []

    def observe_u_turn(left, right):
        turns = original_is_u_turn(left, right)
        if bool(turns):
            detected_turns.append((left, right))
        return turns

    monkeypatch.setattr(nuts, "is_u_turn", observe_u_turn)
    result = run_nuts_with_trace(*arguments, trace_steps=6)
    np.testing.assert_array_equal(result.positions, expected)
    assert len(result.expansions) == 6
    assert result.initial_momenta.shape == (6, 2)
    assert {exp.direction for steps in result.expansions for exp in steps} == {-1, 1}
    turn_stops = [
        steps[-1] for steps in result.expansions if steps[-1].stop_reason == "u_turn"
    ]
    assert {stop.merged for stop in turn_stops} == {True, False}
    for stop, (left, right) in zip(
        turn_stops, detected_turns[: len(turn_stops)], strict=True
    ):
        assert stop.turn_endpoints is not None
        assert stop.turn_endpoints[0] is left
        assert stop.turn_endpoints[1] is right
    key = arguments[-1]
    for i, doublings in enumerate(result.expansions):
        key, step_key = jax.random.split(key)
        momentum_key, *_ = jax.random.split(step_key, 4)
        np.testing.assert_array_equal(
            result.initial_momenta[i],
            jax.random.normal(momentum_key, (2,), dtype=result.positions.dtype),
        )
        reconstructed = result.positions[i : i + 1]
        available = [reconstructed]
        for depth, expansion in enumerate(doublings):
            assert 2 <= len(expansion.path) <= 2**depth + 1
            visited = expansion.path[1:]
            if expansion.direction == -1:
                np.testing.assert_array_equal(expansion.path[0], reconstructed[0])
                reconstructed = np.concatenate((visited[::-1], reconstructed))
            else:
                np.testing.assert_array_equal(expansion.path[0], reconstructed[-1])
                reconstructed = np.concatenate((reconstructed, visited))
            if expansion.merged:
                available.append(visited)
            else:
                assert expansion.stop_reason in ("u_turn", "energy")
        np.testing.assert_array_equal(reconstructed, paths[i])
        assert all(exp.stop_reason is None for exp in doublings[:-1])
        assert doublings[-1].stop_reason in ("u_turn", "max_depth")
        assert np.any(
            np.all(np.concatenate(available) == result.positions[i + 1], axis=1)
        )


def test_nuts_short_runs_record_depth_and_energy_stops():
    def gaussian(theta):
        return -0.5 * (theta @ theta)

    initial = jnp.array([-2.0, -0.5])
    key = jax.random.key(42)
    depth = run_nuts_with_trace(initial, gaussian, 0.1, 1, 1, key, trace_steps=6)
    (expansion,) = depth.expansions[0]
    assert expansion.stop_reason == "max_depth" and expansion.merged
    assert expansion.turn_endpoints is None

    energy = run_nuts_with_trace(initial, gaussian, 100.0, 1, 6, key, trace_steps=6)
    (expansion,) = energy.expansions[0]
    assert expansion.stop_reason == "energy" and not expansion.merged
    assert expansion.turn_endpoints is None
    np.testing.assert_array_equal(energy.positions[1], initial)

    zero = run_nuts_with_trace(initial, gaussian, 0.1, 1, 0, key, trace_steps=6)
    frames = list(nuts_frames(1, zero.expansions))
    assert [frame.phase for frame in frames] == [
        "start",
        "momentum",
        "stop",
        "selected",
        "coverage",
    ]
    assert [frame.completed for frame in frames] == [0, 0, 0, 1, 1]


def test_landing_and_final_coverage_frames_use_the_same_marginal_scales():
    layout = _layout()
    positions = np.vstack(([-2.0, -0.5], np.repeat([[1.0, 0.8]], 14, axis=0)))
    sequence = list(transition_frames(14, ("drift", "noise", "move")))
    frames = sequence[:7] + sequence[-2:]
    assert [frame.completed for frame in frames] == [0, 0, 1, 1, 1, 2, 2, 13, 14]

    def label(ax, frame):
        assert frame.phase != "coverage"
        return "Step detail", "#213543"

    static = plot_sampler_summary(
        layout.grid,
        positions,
        xlim=layout.xlim,
        ylim=layout.ylim,
        marginal_scale_draws=positions[1:],
        x_label_edge_fraction=layout.x_label_edge_fraction,
    )
    try:
        _, top, right = static.axes
        limits = top.get_ylim(), right.get_xlim()
        static.canvas.draw()
        for frame in frames:
            figure = plot_transition_frame(layout, positions, frame, label)
            try:
                joint, x_density, y_density = figure.axes
                start = next(
                    artist
                    for artist in joint.collections
                    if artist.get_label() == "Start"
                )
                show_start = frame in [*frames[:4], frames[-1]]
                assert len(start.get_offsets()) == int(show_start)
                legend = figure.legends[0]
                assert legend.get_texts()[-1].get_text() == "Start"
                np.testing.assert_array_equal(
                    legend.legend_handles[-1].get_sizes(), [32]
                )
                assert (x_density.get_ylim(), y_density.get_xlim()) == limits
                draws = positions[1 : frame.completed + 1]
                for density, values in zip(
                    (x_density, y_density), draws.T, strict=True
                ):
                    hist = density.patches[0].get_data()
                    counts, _ = np.histogram(values, bins=hist.edges)
                    np.testing.assert_allclose(
                        hist.values * np.diff(hist.edges) * max(1, len(values)), counts
                    )
                if frame == frames[-1]:
                    figure.canvas.draw()
                    np.testing.assert_array_equal(
                        figure.canvas.buffer_rgba(), static.canvas.buffer_rgba()
                    )
            finally:
                plt.close(figure)
    finally:
        plt.close(static)


def test_ula_reveals_segments_and_clears_them_when_the_sample_joins_history():
    layout = _layout(marginals=False)
    positions = np.array([[-2, -0.5], [-0.5, 1.5]])
    means = np.array([[-1, 0.5]])
    overlay = partial(_draw_ula, positions=positions, means=means)
    for phase, colors in (
        ("drift", ["#4b525b"]),
        ("noise", ["#4b525b", "#7c858f"]),
        ("move", []),
    ):
        figure = plot_transition_frame(
            layout, positions, TransitionFrame(phase, 1), overlay
        )
        try:
            ax = figure.axes[0]
            assert not ax.texts
            assert [line.get_color() for line in ax.lines] == colors
            assert all(line.get_linestyle() == "-" for line in ax.lines)
            assert all(line.get_linewidth() == 1.2 for line in ax.lines)
            if ax.lines:
                np.testing.assert_array_equal(
                    ax.lines[0].get_xydata(), [positions[0], means[0]]
                )
            if phase == "noise":
                np.testing.assert_array_equal(
                    ax.lines[1].get_xydata(), [means[0], positions[1]]
                )
            dots = [
                collection
                for collection in ax.collections
                if isinstance(collection, PathCollection)
            ]
            assert all(collection.get_facecolors().size for collection in dots)
            landing = [
                dot for dot in dots if np.array_equal(dot.get_offsets(), positions[1:2])
            ]
            mean_dot = [dot for dot in dots if np.array_equal(dot.get_offsets(), means)]
            assert len(mean_dot) == (0 if phase == "move" else 1)
            if phase == "drift":
                assert not landing
            else:
                (sample,) = landing
                alpha = 1 if phase == "noise" else 0.45
                np.testing.assert_array_equal(
                    sample.get_facecolors()[0], to_rgba("#ad481d", alpha=alpha)
                )
        finally:
            plt.close(figure)


def test_mala_uses_langevin_segments_with_mh_decision_markers():
    layout = _layout(marginals=False)
    positions = np.array([[-2, -0.5], [-0.5, 1.5], [-0.5, 1.5]])
    means = np.array([[-1, 0.5], [0, 1.5]])
    result = MHResult(
        positions,
        np.array([True, False]),
        np.array([0.9, 0.1]),
        np.array([[-0.5, 1.5], [1, 1.2]]),
    )
    overlay = partial(_draw_mala, positions=positions, means=means, adjustment=result)
    for phase, step, color in (
        ("proposal", 1, "#7c858f"),
        ("decision", 1, "#146742"),
        ("decision", 2, "#b42e39"),
    ):
        figure = plot_transition_frame(
            layout,
            positions,
            TransitionFrame(phase, step),
            overlay,
            accepted=result.accepted,
        )
        try:
            ax = figure.axes[0]
            assert not ax.texts and not ax.patches
            drift, proposal = [line for line in ax.lines if line.get_linestyle() == "-"]
            assert drift.get_color() == "#4b525b"
            assert proposal.get_color() == color
            assert drift.get_linewidth() == proposal.get_linewidth() == 1.2
            i = step - 1
            np.testing.assert_array_equal(drift.get_xydata(), [positions[i], means[i]])
            np.testing.assert_array_equal(
                proposal.get_xydata(), [means[i], result.proposals[i]]
            )
            if phase == "decision":
                (marker,) = [line for line in ax.lines if line not in (drift, proposal)]
                assert marker.get_markeredgecolor() == color
                assert marker.get_markersize() == 6.25
                np.testing.assert_array_equal(
                    marker.get_xydata()[0], result.proposals[i]
                )
                if result.accepted[i]:
                    assert isinstance(marker.get_marker(), MarkerPath)
                else:
                    assert marker.get_marker() == "x"
        finally:
            plt.close(figure)


def test_hmc_records_the_actual_momentum_without_changing_the_chain():
    initial = jnp.array([-2.0, -0.5])
    key = jax.random.key(42)
    traced = run_hmc_with_trace(initial, banana_log_prob, 0.1, 3, 8, key)
    ordinary = run_hmc(
        initial, banana_log_prob, 0.1, 3, 8, key, record_trajectories=True
    )
    for actual, expected in zip(traced[:4], ordinary, strict=True):
        np.testing.assert_array_equal(actual, expected)

    for momentum in traced.initial_momenta:
        key, step_key = jax.random.split(key)
        momentum_key, _ = jax.random.split(step_key)
        np.testing.assert_array_equal(
            momentum,
            jax.random.normal(momentum_key, initial.shape, dtype=initial.dtype),
        )


def test_hmc_reveals_the_sampled_direction_and_leapfrog_progress():
    frames = list(hmc_frames(1000, 8))
    assert len(frames) == 97
    assert [frame.phase for frame in frames[:7]] == [
        "start",
        "momentum",
        "leapfrog",
        "leapfrog",
        "leapfrog",
        "endpoint",
        "decision",
    ]
    assert [frame.leapfrog_steps for frame in frames[2:5]] == [2, 4, 6]
    assert [frame.completed for frame in frames[:7]] == [0, 0, 0, 0, 0, 0, 1]
    assert frames[-1] == TransitionFrame("coverage", 1000)
    assert [frame.phase for frame in hmc_frames(1, 1)] == [
        "start",
        "momentum",
        "endpoint",
        "decision",
        "coverage",
    ]

    layout = _layout(marginals=False)
    path = np.column_stack((np.linspace(-2, 1, 9), np.linspace(0, 1, 9)))
    states = path[[0, -1]]
    accepted = np.array([True])
    overlay = partial(
        _draw_hmc,
        trajectories=path[None],
        accepted=accepted,
        probabilities=np.array([0.98]),
        initial_momenta=np.array([[0.12, 0.16]]),
    )
    for frame in frames[1:7]:
        figure = plot_transition_frame(
            layout, states, frame, overlay, accepted=accepted
        )
        try:
            ax = figure.axes[0]
            if frame.phase == "momentum":
                (arrow,) = ax.texts
                np.testing.assert_allclose(arrow.xy, path[0] + [0.1296, 0.1728])
                np.testing.assert_array_equal(arrow.xyann, path[0])
                assert arrow.arrow_patch.get_edgecolor() == to_rgba("#7859A6")
                assert np.isclose(arrow.arrow_patch.get_mutation_scale(), 2.16)
                assert not ax.lines
            else:
                count = frame.leapfrog_steps if frame.phase == "leapfrog" else 8
                (trajectory,) = [
                    line for line in ax.lines if line.get_linestyle() == "-"
                ]
                np.testing.assert_array_equal(
                    trajectory.get_xydata(), path[: count + 1]
                )
                assert trajectory.get_linewidth() == 1.2
                assert not ax.texts
                if frame.phase == "decision":
                    assert isinstance(ax.lines[0].get_marker(), MarkerPath)
                    assert ax.lines[0].get_markeredgecolor() == trajectory.get_color()
        finally:
            plt.close(figure)


def test_hmc_rejected_path_uses_a_red_cross():
    layout = _layout(marginals=False)
    states = np.array([[0, 1], [0, 1]])
    path = np.array([[0, 1], [1, 0.5], [2, 0]])
    accepted = np.array([False])
    hmc = plot_transition_frame(
        layout,
        states,
        TransitionFrame("decision", 1),
        partial(
            _draw_hmc,
            trajectories=path[None],
            accepted=accepted,
            probabilities=np.array([0.1]),
            initial_momenta=np.array([[1.0, 0.0]]),
        ),
        accepted=accepted,
    )
    try:
        assert all(
            collection.get_facecolors().size
            for collection in hmc.axes[0].collections
            if isinstance(collection, PathCollection)
        )
        cross, trajectory = hmc.axes[0].lines
        assert cross.get_marker() == "x"
        np.testing.assert_array_equal(cross.get_xydata()[0], path[-1])
        assert cross.get_markeredgecolor() == trajectory.get_color() == "#b42e39"
    finally:
        plt.close(hmc)


def test_nuts_reveals_expansions_before_showing_the_stop_and_selected_sample():
    layout = _layout(marginals=False)
    retained = np.array([[0, 1], [-1, 0.5]])
    discarded = np.array([[0, 1], [1, 0.5], [2, 0]])
    endpoints = (
        IntegratorState(discarded[1], np.array([0.6, 6.0]), np.zeros(2)),
        IntegratorState(discarded[2], np.array([-0.5, 0.1]), np.zeros(2)),
    )
    states = retained
    expansions = [
        [
            NUTSExpansion(-1, retained, True, None),
            NUTSExpansion(1, discarded, False, "u_turn", endpoints),
        ]
    ]
    frames = list(nuts_frames(1, expansions))
    assert [frame.phase for frame in frames] == [
        "start",
        "momentum",
        "expansion",
        "expansion",
        "stop",
        "selected",
        "coverage",
    ]
    assert [frame.completed for frame in frames] == [0, 0, 0, 0, 0, 1, 1]
    overlay = partial(
        _draw_nuts,
        positions=states,
        expansions=expansions,
        initial_momenta=np.array([[0.5, 0.25]]),
    )
    momentum, expansion, stop, selected = [
        plot_transition_frame(layout, states, frames[i], overlay) for i in (1, 3, 4, 5)
    ]
    try:
        (arrow,) = momentum.axes[0].texts
        np.testing.assert_allclose(arrow.xy, states[0] + [0.54, 0.27])
        assert arrow.arrow_patch.get_edgecolor() == to_rgba("#7859A6")
        previous, current = expansion.axes[0].lines
        np.testing.assert_array_equal(previous.get_xydata(), retained)
        np.testing.assert_array_equal(current.get_xydata(), discarded)
        assert previous.get_color() == "#a2aab2"
        assert current.get_color() == "#666a73" and not current.is_dashed()
        assert "Forward expansion" in expansion.texts[0].get_text()
        _, discarded_path, displacement = stop.axes[0].lines
        assert discarded_path.get_linestyle() == "--"
        assert "U-turn detected" in stop.texts[0].get_text()
        assert "Subtree discarded" in stop.texts[0].get_text()
        scale = (
            0.95 * (endpoints[0].theta[1] - layout.ylim[0]) / endpoints[0].momentum[1]
        )
        np.testing.assert_array_equal(displacement.get_xydata(), discarded[1:])
        assert displacement.get_linestyle() == ":"
        assert displacement.get_linewidth() == 0.8
        markers = stop.axes[0].collections[-1]
        expansion_marker = expansion.axes[0].collections[-1]
        np.testing.assert_array_equal(markers.get_offsets(), discarded[1:])
        np.testing.assert_array_equal(
            markers.get_facecolors(), expansion_marker.get_facecolors()
        )
        np.testing.assert_array_equal(markers.get_sizes(), expansion_marker.get_sizes())
        display_momenta = (-endpoints[0].momentum, endpoints[1].momentum)
        for arrow, endpoint, display_momentum in zip(
            stop.axes[0].texts, endpoints, display_momenta, strict=True
        ):
            np.testing.assert_array_equal(arrow.xyann, endpoint.theta)
            np.testing.assert_allclose(
                arrow.xy, endpoint.theta + scale * display_momentum
            )
            assert arrow.arrow_patch.get_edgecolor() == to_rgba("#7859A6")
        assert not expansion.axes[0].texts and not selected.axes[0].texts
        (trajectory,) = selected.axes[0].lines
        np.testing.assert_array_equal(trajectory.get_xydata(), retained)
        landing = selected.axes[0].collections[-1]
        np.testing.assert_array_equal(landing.get_offsets()[0], states[1])
        np.testing.assert_array_equal(landing.get_facecolors()[0], to_rgba("#ad481d"))
    finally:
        for figure in (momentum, expansion, stop, selected):
            plt.close(figure)

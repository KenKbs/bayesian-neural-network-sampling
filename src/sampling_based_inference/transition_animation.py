"""Animate the geometry of Langevin and Hamiltonian sampler transitions."""

from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple

import jax
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sampling_based_inference.animation import (
    _ACCEPTED,
    _INK,
    _PROPOSED,
    _REJECTED,
    _coverage_steps,
    _export_frames,
    _plot_decision,
    _plot_step_label,
)
from sampling_based_inference.samplers.integrators import MINIMAL_NORM_SUBSTEPS
from sampling_based_inference.samplers.langevin import langevin_mean
from sampling_based_inference.samplers.metropolis_hastings import MHResult
from sampling_based_inference.samplers.microcanonical import (
    MicrocanonicalResult,
    MicrocanonicalTrace,
    MomentumRefresh,
)
from sampling_based_inference.samplers.nuts import (
    NUTSExpansion,
    NUTSTraceResult,
    TurnEndpoints,
)
from sampling_based_inference.visualization import (
    _SAMPLE,
    TargetGrid,
    plot_sampler_summary,
)

NUTS_DETAILED_STEPS = 6
_DETAILED_STEPS = 12
_LANGEVIN_DRIFT = "#4b525b"
_LANGEVIN_NOISE = "#7c858f"
_MOMENTUM = "#7859A6"
_MOMENTUM_SCALE = 1.08
_NUTS_RETAINED = "#a2aab2"
_NUTS_ENDPOINT_SIZE = 9
_STOP_LABELS = {
    "u_turn": "U-turn detected",
    "energy": "Energy cutoff",
    "max_depth": "Depth limit reached",
}

Phase = Literal[
    "start",
    "drift",
    "noise",
    "proposal",
    "move",
    "decision",
    "momentum",
    "leapfrog",
    "endpoint",
    "expansion",
    "stop",
    "substep",
    "refresh",
    "selected",
    "coverage",
]


class TransitionFrame(NamedTuple):
    phase: Phase
    step: int
    expansion: int = 0
    leapfrog_steps: int = 0
    substep: int = 0

    @property
    def completed(self) -> int:
        if self.phase in ("start", "coverage", "noise", "move", "decision", "selected"):
            return self.step
        return self.step - 1


class FrameLayout(NamedTuple):
    grid: TargetGrid
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    show_marginals: bool
    x_label_edge_fraction: float | None = None


def transition_frames(
    draws: int, phases: tuple[Phase, ...]
) -> Iterator[TransitionFrame]:
    if draws < 1:
        raise ValueError("An animation requires at least one transition.")
    detailed = min(_DETAILED_STEPS, draws)
    yield TransitionFrame("start", 0)
    for step in range(1, detailed + 1):
        for phase in phases:
            yield TransitionFrame(phase, step)
    for completed in _coverage_steps(draws, detailed):
        yield TransitionFrame("coverage", completed)


def nuts_frames(
    draws: int, expansions: list[list[NUTSExpansion]]
) -> Iterator[TransitionFrame]:
    if not 1 <= len(expansions) <= min(NUTS_DETAILED_STEPS, draws):
        raise ValueError("NUTS animation requires up to six recorded transitions.")
    yield TransitionFrame("start", 0)
    for step, doublings in enumerate(expansions, 1):
        yield TransitionFrame("momentum", step)
        for index in range(len(doublings)):
            yield TransitionFrame("expansion", step, index)
        yield TransitionFrame("stop", step)
        yield TransitionFrame("selected", step)
    for completed in _coverage_steps(draws, len(expansions)):
        yield TransitionFrame("coverage", completed)


def hmc_frames(draws: int, integration_steps: int) -> Iterator[TransitionFrame]:
    """Reveal up to three partial trajectories before the Hamiltonian proposal."""
    prefixes = sorted({quarter * integration_steps // 4 for quarter in (1, 2, 3)} - {0})
    for frame in transition_frames(
        draws, ("momentum", "leapfrog", "endpoint", "decision")
    ):
        if frame.phase == "leapfrog":
            for count in prefixes:
                yield frame._replace(leapfrog_steps=count)
        else:
            yield frame


def microcanonical_frames(refresh_types: np.ndarray) -> Iterator[TransitionFrame]:
    """Reveal each substep, then show sample coverage from the same run."""
    draws = len(refresh_types)
    if draws < 1:
        raise ValueError("An animation requires at least one transition.")
    detailed = min(_DETAILED_STEPS, draws)
    steps = list(range(1, detailed + 1))
    bounces = np.flatnonzero(refresh_types == MomentumRefresh.FULL_BOUNCE)
    if bounces.size and bounces[0] >= detailed:
        steps.append(int(bounces[0]) + 1)

    yield TransitionFrame("start", 0)
    yield TransitionFrame("momentum", 1)
    previous = 0
    for step in steps:
        if step > previous + 1:
            yield TransitionFrame("coverage", step - 1)
        for substep in range(len(MINIMAL_NORM_SUBSTEPS)):
            yield TransitionFrame("substep", step, substep=substep)
        if refresh_types[step - 1] != MomentumRefresh.NONE:
            yield TransitionFrame("refresh", step)
        yield TransitionFrame("selected", step)
        previous = step
    for completed in _coverage_steps(draws, steps[-1]):
        yield TransitionFrame("coverage", completed)


def plot_transition_frame(
    layout: FrameLayout,
    positions: np.ndarray,
    frame: TransitionFrame,
    overlay: Callable[[Axes, TransitionFrame], tuple[str, str]],
    *,
    accepted: np.ndarray | None = None,
) -> Figure:
    highlight_latest = frame.phase in ("noise", "selected") or (
        frame.phase == "decision"
        and accepted is not None
        and bool(accepted[frame.step - 1])
    )
    figure = plot_sampler_summary(
        layout.grid,
        positions[: frame.completed + 1],
        xlim=layout.xlim,
        ylim=layout.ylim,
        show_marginals=layout.show_marginals,
        marginal_scale_draws=positions[1:],
        x_label_edge_fraction=layout.x_label_edge_fraction,
        show_latest_draw=not highlight_latest,
        show_start=(
            frame.step == len(positions) - 1
            if frame.phase == "coverage"
            else frame.step <= 1
        ),
    )
    if frame.phase == "coverage":
        return figure

    ax = figure.axes[0]
    if frame.phase == "start":
        label, color = "Initial position", _INK
    else:
        detail, color = overlay(ax, frame)
        label = f"Step {frame.step}   ·   {detail}"
    _plot_step_label(figure, label, color)
    return figure


def _export_transitions(
    layout: FrameLayout,
    positions: np.ndarray,
    frames: Iterable[TransitionFrame],
    overlay: Callable[[Axes, TransitionFrame], tuple[str, str]],
    output_dir: Path,
    slide_title: str,
    *,
    accepted: np.ndarray | None = None,
) -> None:
    if not np.isfinite(positions).all():
        raise ValueError(f"{slide_title}: chain contains non-finite positions")
    figures = (
        plot_transition_frame(
            layout,
            positions,
            frame,
            overlay,
            accepted=accepted,
        )
        for frame in frames
    )
    _export_frames(figures, output_dir, slide_title)


def _decision_label(accepted: bool, probability: float) -> str:
    outcome = "Accepted" if accepted else "Rejected"
    return f"{outcome}   ·   α = {probability:.2g}"


def _plot_langevin_segment(
    ax: Axes, start: np.ndarray, end: np.ndarray, color: str
) -> None:
    ax.plot(
        *np.stack((start, end)).T,
        color=color,
        linewidth=1.2,
        solid_capstyle="round",
        zorder=5,
    )


def _plot_langevin_drift(ax: Axes, origin: np.ndarray, mean: np.ndarray) -> None:
    _plot_langevin_segment(ax, origin, mean, _LANGEVIN_DRIFT)
    ax.scatter(*mean, s=9, color=_LANGEVIN_DRIFT, linewidths=0, zorder=6)


def _draw_ula(
    ax: Axes,
    frame: TransitionFrame,
    positions: np.ndarray,
    means: np.ndarray,
) -> tuple[str, str]:
    if frame.phase == "move":
        return "Sample added", _INK

    i = frame.step - 1
    mean, landing = means[i], positions[i + 1]
    _plot_langevin_drift(ax, positions[i], mean)
    if frame.phase == "drift":
        return "Gradient drift", _INK

    _plot_langevin_segment(ax, mean, landing, _LANGEVIN_NOISE)
    ax.scatter(*landing, s=18, color=_SAMPLE, linewidths=0, zorder=7)
    return "Gaussian noise", _INK


def _draw_mala(
    ax: Axes,
    frame: TransitionFrame,
    positions: np.ndarray,
    means: np.ndarray,
    adjustment: MHResult,
) -> tuple[str, str]:
    i = frame.step - 1
    mean = means[i]
    _plot_langevin_drift(ax, positions[i], mean)
    if frame.phase == "drift":
        return "Gradient drift", _INK

    candidate = adjustment.proposals[i]
    if frame.phase == "proposal":
        _plot_langevin_segment(ax, mean, candidate, _LANGEVIN_NOISE)
        ax.scatter(*candidate, s=18, color=_LANGEVIN_NOISE, linewidths=0, zorder=7)
        return "Langevin proposal", _INK

    accepted = bool(adjustment.accepted[i])
    color = _plot_decision(ax, candidate, accepted)
    _plot_langevin_segment(ax, mean, candidate, color)
    return _decision_label(accepted, adjustment.acceptance_probabilities[i]), color


def export_langevin_frames(
    layout: FrameLayout,
    positions: jax.Array,
    *,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
    output_dir: Path,
    slide_title: str,
    adjustment: MHResult | None = None,
) -> None:
    evaluate_mean = jax.vmap(
        partial(langevin_mean, log_prob=log_prob, step_size=step_size)
    )
    means = np.asarray(evaluate_mean(positions[:-1][:_DETAILED_STEPS]))
    states = np.asarray(positions)
    if adjustment is None:
        phases = ("drift", "noise", "move")
        overlay = partial(_draw_ula, positions=states, means=means)
    else:
        phases = ("drift", "proposal", "decision")
        adjustment = MHResult(*(np.asarray(field) for field in adjustment))
        overlay = partial(
            _draw_mala,
            positions=states,
            means=means,
            adjustment=adjustment,
        )
    _export_transitions(
        layout,
        states,
        transition_frames(len(states) - 1, phases),
        overlay,
        output_dir,
        slide_title,
        accepted=None if adjustment is None else adjustment.accepted,
    )


def _plot_momentum_arrow(
    ax: Axes,
    origin: np.ndarray,
    momentum: np.ndarray,
    *,
    scale: float = _MOMENTUM_SCALE,
    color: str = _MOMENTUM,
    linestyle: str = "-",
) -> None:
    displacement = scale * momentum
    length = np.linalg.norm(displacement)
    if np.isfinite(length) and length > 0:
        ax.annotate(
            "",
            xy=origin + displacement,
            xytext=origin,
            arrowprops=dict(
                arrowstyle="->,head_length=0.25,head_width=0.16",
                color=color,
                linestyle=linestyle,
                lw=1.1,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=min(8, 10 * length),
            ),
            zorder=5,
        )


def _plot_u_turn(ax: Axes, endpoints: TurnEndpoints) -> None:
    minus, plus = endpoints
    origins = np.asarray([minus.theta, plus.theta])
    ax.plot(
        *origins.T,
        color=_PROPOSED,
        linewidth=0.8,
        linestyle=":",
        dash_capstyle="round",
        zorder=5,
    )
    ax.scatter(
        *origins.T, s=_NUTS_ENDPOINT_SIZE, color=_PROPOSED, linewidths=0, zorder=6
    )

    # The minus endpoint advances with a negative integration step.
    momenta = np.stack((-np.asarray(minus.momentum), np.asarray(plus.momentum)))
    lower, upper = np.array([ax.get_xlim(), ax.get_ylim()]).T
    room = np.where(momenta > 0, upper - origins, origins - lower)
    # Fit the pair together, preserving their relative lengths.
    toward_edge = (room > 0) & (momenta != 0)
    max_scale = np.min(room[toward_edge] / np.abs(momenta[toward_edge]), initial=np.inf)
    scale = min(_MOMENTUM_SCALE, 0.95 * max_scale)
    for origin, momentum in zip(origins, momenta, strict=True):
        _plot_momentum_arrow(ax, origin, momentum, scale=scale)


def _draw_hmc(
    ax: Axes,
    frame: TransitionFrame,
    trajectories: np.ndarray,
    accepted: np.ndarray,
    probabilities: np.ndarray,
    initial_momenta: np.ndarray,
) -> tuple[str, str]:
    i = frame.step - 1
    path = trajectories[i]
    if frame.phase == "momentum":
        _plot_momentum_arrow(ax, path[0], initial_momenta[i])
        return "Momentum resampling", _INK

    color = _PROPOSED
    label = "Hamiltonian proposal"
    label_color = _INK
    if frame.phase == "leapfrog":
        count = frame.leapfrog_steps
        label = f"Leapfrog integration ({count}/{len(path) - 1})"
        path = path[: count + 1]
    elif frame.phase == "decision":
        decision = bool(accepted[i])
        color = label_color = _ACCEPTED if decision else _REJECTED
        label = _decision_label(decision, probabilities[i])
        if np.isfinite(path[-1]).all():
            _plot_decision(ax, path[-1], decision)

    ax.plot(*path.T, color=color, linewidth=1.2, solid_capstyle="round", zorder=4)
    if frame.phase != "decision" and np.isfinite(path[-1]).all():
        size = 9 if frame.phase == "leapfrog" else 18
        ax.scatter(*path[-1], s=size, color=color, linewidths=0, zorder=7)
    return label, label_color


def export_hmc_frames(
    layout: FrameLayout,
    positions: jax.Array,
    accepted: jax.Array,
    probabilities: jax.Array,
    trajectories: jax.Array,
    initial_momenta: jax.Array,
    *,
    output_dir: Path,
    slide_title: str,
) -> None:
    states, decisions, alphas, paths, momenta = map(
        np.asarray, (positions, accepted, probabilities, trajectories, initial_momenta)
    )
    _export_transitions(
        layout,
        states,
        hmc_frames(len(states) - 1, paths.shape[1] - 1),
        partial(
            _draw_hmc,
            trajectories=paths,
            accepted=decisions,
            probabilities=alphas,
            initial_momenta=momenta,
        ),
        output_dir,
        slide_title,
        accepted=decisions,
    )


def _draw_nuts(
    ax: Axes,
    frame: TransitionFrame,
    positions: np.ndarray,
    expansions: list[list[NUTSExpansion]],
    initial_momenta: np.ndarray,
) -> tuple[str, str]:
    i = frame.step - 1
    if frame.phase == "momentum":
        _plot_momentum_arrow(ax, positions[i], initial_momenta[i])
        return "Momentum resampling", _INK

    steps = expansions[i]
    expanding = frame.phase == "expansion"
    visible = steps[: frame.expansion + 1] if expanding else steps
    for index, doubling in enumerate(visible):
        active = expanding and index == frame.expansion
        discarded = not active and not doubling.merged
        if discarded and frame.phase == "selected":
            continue
        ax.plot(
            *doubling.path.T,
            linestyle=(0, (2, 1.7)) if discarded else "-",
            color=_PROPOSED if active or discarded else _NUTS_RETAINED,
            linewidth=1.2,
            solid_capstyle="round",
            zorder=5 if active or discarded else 4,
        )
        if active and np.isfinite(doubling.path[-1]).all():
            ax.scatter(
                *doubling.path[-1],
                s=_NUTS_ENDPOINT_SIZE,
                color=_PROPOSED,
                linewidths=0,
                zorder=6,
            )

    if frame.phase == "selected":
        state = positions[frame.step]
        ax.scatter(*state, s=18, color=_SAMPLE, linewidths=0, zorder=7)
        if np.array_equal(state, positions[i]):
            return "Starting position selected", _INK
        return "Next sample selected", _INK

    if frame.phase == "stop":
        if not steps:
            return _STOP_LABELS["max_depth"], _INK
        last = steps[-1]
        assert last.stop_reason is not None
        if last.turn_endpoints is not None:
            _plot_u_turn(ax, last.turn_endpoints)
        label = _STOP_LABELS[last.stop_reason]
        if not last.merged:
            label += "   ·   Subtree discarded"
        return label, _INK

    doubling = steps[frame.expansion]
    direction = "Forward" if doubling.direction == 1 else "Backward"
    count = len(doubling.path) - 1
    units = "leapfrog step" if count == 1 else "leapfrog steps"
    return f"{direction} expansion   ·   {count} {units}", _INK


def export_nuts_frames(
    layout: FrameLayout,
    result: NUTSTraceResult,
    *,
    output_dir: Path,
    slide_title: str,
) -> None:
    positions = np.asarray(result.positions)
    expansions = [
        [step._replace(path=np.asarray(step.path)) for step in transition]
        for transition in result.expansions
    ]
    _export_transitions(
        layout,
        positions,
        nuts_frames(len(positions) - 1, expansions),
        partial(
            _draw_nuts,
            positions=positions,
            expansions=expansions,
            initial_momenta=np.asarray(result.initial_momenta),
        ),
        output_dir,
        slide_title,
    )


def _draw_microcanonical(
    ax: Axes, frame: TransitionFrame, trace: MicrocanonicalTrace
) -> tuple[str, str]:
    i = frame.step - 1
    path = trace.substep_positions[i]
    directions = trace.substep_directions[i]
    if frame.phase == "momentum":
        _plot_momentum_arrow(ax, path[0], directions[0])
        return "Initial momentum direction", _INK

    checkpoint = frame.substep + 1 if frame.phase == "substep" else len(path) - 1
    current = path[checkpoint]
    ax.plot(
        *path[: checkpoint + 1].T,
        color=_PROPOSED,
        linewidth=1.2,
        solid_capstyle="round",
        zorder=4,
    )
    if frame.phase == "selected":
        ax.scatter(*current, s=18, color=_SAMPLE, linewidths=0, zorder=7)
        return "Sample retained", _INK

    ax.scatter(*current, s=9, color=_PROPOSED, linewidths=0, zorder=6)
    if frame.phase == "substep":
        kind = trace.substep_types[frame.substep]
        if kind == "momentum":
            _plot_momentum_arrow(
                ax, current, directions[checkpoint - 1], color=_LANGEVIN_NOISE
            )
        _plot_momentum_arrow(ax, current, directions[checkpoint])
        return f"{kind.capitalize()} update ({checkpoint}/{len(path) - 1})", _INK

    previous = directions[-1]
    if trace.refresh_types[i] == MomentumRefresh.PARTIAL_REFRESHMENT:
        retained = float(trace.refresh_direction_scale) * previous
        noise = float(trace.refresh_noise_scale) * trace.refresh_noise[i]
        _plot_momentum_arrow(ax, current, retained, color=_LANGEVIN_NOISE)
        _plot_momentum_arrow(
            ax,
            current + _MOMENTUM_SCALE * retained,
            noise,
            color=_LANGEVIN_NOISE,
            linestyle=":",
        )
        label = "Partial momentum refresh"
    else:
        _plot_momentum_arrow(ax, current, previous, color=_LANGEVIN_NOISE)
        label = "Full momentum bounce"
    _plot_momentum_arrow(ax, current, trace.final_directions[i])
    return label, _INK


def export_microcanonical_frames(
    layout: FrameLayout,
    result: MicrocanonicalResult,
    *,
    output_dir: Path,
    slide_title: str,
) -> None:
    """Export frames using only the recorded microcanonical run."""
    trace = result.trace
    if trace is None:
        raise ValueError("Microcanonical animation requires a recorded chain.")
    positions = np.asarray(result.positions)
    trace = trace._replace(
        substep_positions=np.asarray(trace.substep_positions),
        substep_directions=np.asarray(trace.substep_directions),
        final_directions=np.asarray(trace.final_directions),
        refresh_types=np.asarray(trace.refresh_types),
        refresh_noise=np.asarray(trace.refresh_noise),
        refresh_direction_scale=np.asarray(trace.refresh_direction_scale),
        refresh_noise_scale=np.asarray(trace.refresh_noise_scale),
    )
    _export_transitions(
        layout,
        positions,
        microcanonical_frames(trace.refresh_types),
        partial(_draw_microcanonical, trace=trace),
        output_dir,
        slide_title,
    )

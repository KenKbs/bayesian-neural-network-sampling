"""Animate the transition geometry of Langevin, HMC, and NUTS samplers."""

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
    _plot_arrow,
    _plot_decision,
    _plot_step_label,
)
from sampling_based_inference.samplers.langevin import langevin_mean
from sampling_based_inference.samplers.metropolis_hastings import MHResult
from sampling_based_inference.samplers.nuts import NUTSExpansion, NUTSTraceResult
from sampling_based_inference.visualization import (
    _SAMPLE,
    TargetGrid,
    plot_sampler_summary,
)

NUTS_DETAILED_STEPS = 6
_DETAILED_STEPS = 12
_DRIFT = "#316d92"
_LANGEVIN_DRIFT = "#4b525b"
_LANGEVIN_NOISE = "#7c858f"
_HMC_MOMENTUM = "#7859A6"
_HMC_MOMENTUM_SCALE = 1.08
_BACKWARD = "#665681"
_STOP_LABELS = {
    "u_turn": "U-turn",
    "energy": "Energy cutoff",
    "max_depth": "Depth limit",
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
    "selected",
    "coverage",
]


class TransitionFrame(NamedTuple):
    phase: Phase
    step: int
    expansion: int = 0
    leapfrog_steps: int = 0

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
        if not doublings:  # Zero permitted doublings.
            yield TransitionFrame("stop", step)
        for index in range(len(doublings)):
            yield TransitionFrame("expansion", step, index)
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
        displacement = _HMC_MOMENTUM_SCALE * initial_momenta[i]
        length = np.linalg.norm(displacement)
        if np.isfinite(length) and length > 0:
            ax.annotate(
                "",
                xy=path[0] + displacement,
                xytext=path[0],
                arrowprops=dict(
                    arrowstyle="->,head_length=0.25,head_width=0.16",
                    color=_HMC_MOMENTUM,
                    lw=1.1,
                    shrinkA=0,
                    shrinkB=0,
                    mutation_scale=min(8, 10 * length),
                ),
                zorder=5,
            )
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
) -> tuple[str, str]:
    if frame.phase == "stop":
        return _STOP_LABELS["max_depth"], _INK

    steps = expansions[frame.step - 1]
    selected = frame.phase == "selected"
    for index, doubling in enumerate(
        steps if selected else steps[: frame.expansion + 1]
    ):
        active = not selected and index == frame.expansion
        direction_color = _DRIFT if doubling.direction == 1 else _BACKWARD
        color = direction_color if active else _PROPOSED
        ax.plot(
            *doubling.path.T,
            linestyle="-" if doubling.merged else "--",
            color=color,
            alpha=1 if active else 0.65,
            linewidth=1.4 if active else 1,
            zorder=5 if active else 4,
        )
        if active and np.isfinite(doubling.path[-2:]).all():
            _plot_arrow(ax, doubling.path[-2], doubling.path[-1], color, shrink=0)

    if selected:
        state = positions[frame.step]
        ax.scatter(
            *state,
            s=28,
            marker="D",
            color=_INK,
            edgecolors="white",
            linewidths=0.8,
            zorder=7,
        )
        previous = positions[frame.step - 1]
        if np.array_equal(state, previous):
            return "Selected the starting position", _INK
        return "Selected a trajectory position", _INK

    doubling = steps[frame.expansion]
    direction = "Forward" if doubling.direction == 1 else "Backward"
    count = len(doubling.path) - 1
    units = "step" if count == 1 else "steps"
    label = f"{direction}   ·   {count} {units}"
    if doubling.stop_reason is not None:
        label += f"   ·   {_STOP_LABELS[doubling.stop_reason]}"
    if not doubling.merged:
        label += " (discarded)"
    return label, _INK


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
        partial(_draw_nuts, positions=positions, expansions=expansions),
        output_dir,
        slide_title,
    )

"""Draw Metropolis–Hastings frames and export Beamer-ready frame sequences."""

import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.path import Path as MarkerPath

from sampling_based_inference.samplers.metropolis_hastings import MHResult
from sampling_based_inference.visualization import TargetGrid, plot_sampler_summary

logger = logging.getLogger(__name__)

_PROPOSED = "#666a73"
_ACCEPTED = "#146742"
_REJECTED = "#b42e39"
_CHECKMARK = MarkerPath([(-0.5, 0), (-0.17, -0.34), (0.5, 0.43)])
_INK = "#213543"
_SCALE = "#586b84"


class MHFrame(NamedTuple):
    phase: Literal["start", "scale", "proposal", "decision", "coverage"]
    step: int

    @property
    def completed(self) -> int:
        """Number of resolved transitions to include in the cloud and histograms."""
        return self.step - 1 if self.phase in ("scale", "proposal") else self.step


def mh_frames(draws: int) -> Iterator[MHFrame]:
    """Explain up to 12 proposals, then reveal all draws in up to 24 batches."""
    if draws < 1:
        raise ValueError("An animation requires at least one transition.")
    yield MHFrame("start", 0)
    detailed = min(12, draws)
    for step in range(1, detailed + 1):
        yield MHFrame("scale", step)
        yield MHFrame("proposal", step)
        yield MHFrame("decision", step)

    for completed in _coverage_steps(draws, detailed):
        yield MHFrame("coverage", completed)


def _coverage_steps(draws: int, detailed: int) -> Iterator[int]:
    remaining = draws - detailed
    batches = min(24, remaining)
    for batch in range(1, batches + 1):
        yield detailed + batch * remaining // batches
    if not remaining:
        yield draws


def _plot_scale(ax: Axes, center: np.ndarray, radius: float) -> None:
    ax.add_patch(
        Circle(
            center,
            radius,
            fill=False,
            edgecolor=_SCALE,
            linewidth=1.2,
            linestyle="--",
            zorder=4,
        )
    )


def _plot_proposal(ax: Axes, candidate: np.ndarray) -> None:
    ax.scatter(
        *candidate,
        marker="o",
        s=36,
        facecolors="white",
        edgecolors=_PROPOSED,
        linewidths=1.4,
        zorder=7,
    )


def _plot_decision(ax: Axes, candidate: np.ndarray, accepted: bool) -> str:
    color = _ACCEPTED if accepted else _REJECTED
    ax.plot(
        *candidate,
        linestyle="none",
        marker=_CHECKMARK if accepted else "x",
        markersize=6.25,
        markerfacecolor="none",
        markeredgecolor=color,
        markeredgewidth=1.7,
        zorder=7,
    )
    return color


def _plot_arrow(
    ax: Axes, origin: np.ndarray, end: np.ndarray, color: str, *, shrink: float = 4
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=origin,
        arrowprops=dict(arrowstyle="->", color=color, lw=1.1, shrinkB=shrink),
        zorder=5,
    )


def _plot_current(ax: Axes, position: np.ndarray) -> None:
    ax.scatter(
        *position,
        s=85,
        facecolors="none",
        edgecolors=_INK,
        linewidths=1.2,
        zorder=6,
    )


def _plot_step_label(
    fig: Figure, label: str, color: str = _INK, *, with_title: bool = False
) -> None:
    y, alignment = (0.905, "bottom") if with_title else (0.987, "top")
    fig.text(0.5, y, label, ha="center", va=alignment, color=color, fontsize=8)


def plot_mh_frame(
    grid: TargetGrid,
    result: MHResult,
    frame: MHFrame,
    *,
    step_size: float,
    limits: tuple[float, float],
    show_marginals: bool,
    ylim: tuple[float, float] | None = None,
    title: str | None = None,
    x_label_edge_fraction: float | None = None,
) -> Figure:
    """Render a snapshot from actual chain states, proposals, and decisions."""
    accepted = frame.phase == "decision" and bool(result.accepted[frame.step - 1])
    fig = plot_sampler_summary(
        grid,
        result.positions[: frame.completed + 1],
        xlim=limits,
        ylim=limits if ylim is None else ylim,
        title=title,
        show_marginals=show_marginals,
        marginal_scale_draws=result.positions[1:],
        x_label_edge_fraction=x_label_edge_fraction,
        show_latest_draw=not accepted,
        show_start=(
            frame.step == len(result.positions) - 1
            if frame.phase == "coverage"
            else frame.step <= 1
        ),
    )
    if frame.phase == "coverage":
        return fig

    ax = fig.axes[0]
    color = _INK
    label = "Initial position"
    if frame.phase != "start":
        i = frame.step - 1
        origin, candidate = result.positions[i], result.proposals[i]
        _plot_scale(ax, origin, step_size)
        label = f"Step {frame.step}   ·   Proposal scale σ = {step_size:g}"
        if frame.phase in ("proposal", "decision"):
            if frame.phase == "proposal":
                arrow_color = _PROPOSED
                label = f"Step {frame.step}   ·   Proposed position"
                _plot_proposal(ax, candidate)
            else:
                outcome = "Accepted" if accepted else "Rejected"
                color = arrow_color = _plot_decision(ax, candidate, accepted)
                alpha = result.acceptance_probabilities[i]
                label = f"Step {frame.step}   ·   {outcome}   ·   α = {alpha:.2g}"
            _plot_arrow(ax, origin, candidate, arrow_color)
    _plot_current(ax, result.positions[frame.completed])
    _plot_step_label(fig, label, color, with_title=bool(title))
    return fig


def _beamer_slide(slide_title: str, package: str, content: str) -> str:
    return (
        r"""\documentclass[8pt]{beamer}
\usefonttheme{professionalfonts}
\usefonttheme[onlymath]{serif}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
"""
        + rf"\usepackage{{{package}}}"
        + "\n"
        + r"""\setbeamertemplate{navigation symbols}{}
\begin{document}
"""
        + rf"\begin{{frame}}[t]{{{slide_title}}}"
        + "\n"
        + "\\centering\n\\makebox[\\linewidth][c]{%\n"
        + content
        + "\n}\n\\end{frame}\n\\end{document}\n"
    )


def _beamer_example(last_frame: int, slide_title: str) -> str:
    content = (
        r"  \animategraphics[controls,poster=last,width=.96\paperwidth,"
        r"totalheight=.84\paperheight,%"
        "\n"
        r"    keepaspectratio]{3}{frame_}{0000}" + f"{{{last_frame:04d}}}"
    )
    return _beamer_slide(slide_title, "animate", content)


def write_final_slide(summary: Path, destination: Path, slide_title: str) -> None:
    """Write the standalone slide source next to its vector figure."""
    content = (
        r"  \includegraphics[width=.96\paperwidth,height=.84\paperheight,"
        "keepaspectratio]%\n"
        f"    {{{summary.name}}}"
    )
    destination.write_text(
        _beamer_slide(slide_title, "graphicx", content), encoding="utf-8"
    )


def _publish_frames(staged: Path, destination: Path) -> None:
    """Replace only the managed files, with rollback if publication fails."""
    destination.mkdir(exist_ok=True)
    backup = staged.parent / "previous"
    backup.mkdir()
    lock = destination.parent / f".{destination.name}.publishing"
    lock.mkdir()  # Concurrent exporters may render independently, but publish singly.
    installed = []
    try:
        old_files = list(destination.glob("frame_[0-9][0-9][0-9][0-9].png"))
        example = destination / "example.tex"
        if example.exists():
            old_files.append(example)
        try:
            for old in old_files:
                old.replace(backup / old.name)
            for new in staged.iterdir():
                installed.append(new.replace(destination / new.name))
        except BaseException:
            for path in installed:
                path.unlink()
            for old in backup.iterdir():
                old.replace(destination / old.name)
            raise
    finally:
        lock.rmdir()


def export_mh_frames(
    grid: TargetGrid,
    result: MHResult,
    *,
    step_size: float,
    limits: tuple[float, float],
    title: str,
    output_dir: Path,
    show_marginals: bool = True,
    ylim: tuple[float, float] | None = None,
    x_label_edge_fraction: float | None = None,
) -> None:
    """Save fixed-size PNGs and a Beamer example that references this frame range."""
    # Transfer the recorded run from JAX once, before rendering individual frames.
    result = MHResult(*(np.asarray(field) for field in result))
    if not np.isfinite(result.positions).all():
        raise ValueError(f"{title}: chain contains non-finite positions")
    figures = (
        plot_mh_frame(
            grid,
            result,
            frame,
            step_size=step_size,
            limits=limits,
            show_marginals=show_marginals,
            ylim=ylim,
            x_label_edge_fraction=x_label_edge_fraction,
        )
        for frame in mh_frames(len(result.positions) - 1)
    )
    _export_frames(figures, output_dir, "Metropolis--Hastings")


def _export_frames(
    figures: Iterable[Figure], output_dir: Path, slide_title: str
) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "frames"
        staged.mkdir()
        count = 0
        for index, figure in enumerate(figures):
            try:
                figure.savefig(staged / f"frame_{index:04d}.png", dpi=360)
            finally:
                plt.close(figure)
            count += 1
        if not count:
            raise ValueError("An animation requires at least one frame.")
        (staged / "example.tex").write_text(
            _beamer_example(count - 1, slide_title), encoding="utf-8"
        )
        _publish_frames(staged, output_dir)
    logger.info("Saved %d frames and Beamer source in %s", count, output_dir)

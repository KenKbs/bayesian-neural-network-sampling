"""Export numbered frames for a random-walk Metropolis–Hastings run."""

import logging
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from sampling_based_inference.samplers.metropolis_hastings import MHResult
from sampling_based_inference.visualization import TargetGrid, plot_sampler_summary

logger = logging.getLogger(__name__)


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

    remaining = draws - detailed
    batches = min(24, remaining)
    for batch in range(1, batches + 1):
        yield MHFrame("coverage", detailed + batch * remaining // batches)
    if not remaining:
        yield MHFrame("coverage", draws)


def plot_mh_frame(
    grid: TargetGrid,
    result: MHResult,
    frame: MHFrame,
    *,
    step_size: float,
    limits: tuple[float, float],
    title: str,
    show_marginals: bool,
) -> Figure:
    """Render a snapshot from actual chain states, proposals, and decisions."""
    fig = plot_sampler_summary(
        grid,
        result.positions[: frame.completed + 1],
        xlim=limits,
        ylim=limits,
        title=title,
        show_marginals=show_marginals,
        marginal_scale_draws=result.positions[1:],
    )
    if frame.phase == "coverage":
        return fig

    ax = fig.axes[0]
    ink = "#213543"
    color = ink
    label = "Initial position"
    if frame.phase != "start":
        i = frame.step - 1
        origin, candidate = result.positions[i], result.proposals[i]
        ax.add_patch(
            Circle(
                origin,
                step_size,
                fill=False,
                edgecolor="#586b84",
                linewidth=1.2,
                linestyle="--",
                zorder=4,
            )
        )
        label = f"Step {frame.step}   ·   Proposal scale σ = {step_size:g}"
        if frame.phase in ("proposal", "decision"):
            ax.annotate(
                "",
                xy=candidate,
                xytext=origin,
                arrowprops=dict(arrowstyle="->", color="#6d6479", lw=1.1),
                zorder=5,
            )
            if frame.phase == "proposal":
                label = f"Step {frame.step}   ·   Proposed position"
                ax.scatter(
                    *candidate,
                    marker="o",
                    s=36,
                    facecolors="white",
                    edgecolors="#685377",
                    linewidths=1.4,
                    zorder=7,
                )
            else:
                accepted = bool(result.accepted[i])
                outcome = "Accepted" if accepted else "Rejected"
                color = "#146742" if accepted else "#b42e39"
                alpha = result.acceptance_probabilities[i]
                label = f"Step {frame.step}   ·   {outcome}   ·   α = {alpha:.2g}"
                ax.scatter(
                    *candidate,
                    marker="o" if accepted else "x",
                    s=39,
                    color=color,
                    linewidths=1.7,
                    zorder=7,
                )
    ax.scatter(
        *result.positions[frame.completed],
        s=85,
        facecolors="none",
        edgecolors=ink,
        linewidths=1.2,
        zorder=6,
    )
    fig.text(0.5, 0.905, label, ha="center", va="bottom", color=color, fontsize=8)
    return fig


def _beamer_example(last_frame: int) -> str:
    return (
        r"""\documentclass[8pt]{beamer}
\usepackage{animate}
\setbeamertemplate{navigation symbols}{}
\begin{document}
\begin{frame}{Random-walk Metropolis--Hastings}
\centering
\animategraphics[controls,poster=last,width=.44\textwidth]{3}{frame_}{0000}"""
        + f"{{{last_frame:04d}}}\n"
        + "\\end{frame}\n\\end{document}\n"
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
) -> None:
    """Save fixed-size PNGs and a Beamer example that references this frame range."""
    # Transfer the recorded run from JAX once, before rendering individual frames.
    result = MHResult(*(np.asarray(field) for field in result))
    if not np.isfinite(result.positions).all():
        raise ValueError(f"{title}: chain contains non-finite positions")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "frames"
        staged.mkdir()
        for index, frame in enumerate(mh_frames(len(result.positions) - 1)):
            figure = plot_mh_frame(
                grid,
                result,
                frame,
                step_size=step_size,
                limits=limits,
                title=title,
                show_marginals=show_marginals,
            )
            try:
                figure.savefig(staged / f"frame_{index:04d}.png", dpi=180)
            finally:
                plt.close(figure)
        (staged / "example.tex").write_text(_beamer_example(index), encoding="utf-8")
        _publish_frames(staged, output_dir)
    logger.info("Saved %d frames and Beamer source in %s", index + 1, output_dir)

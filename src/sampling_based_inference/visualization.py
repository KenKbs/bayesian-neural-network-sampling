from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation
from mpl_toolkits.axes_grid1 import make_axes_locatable


def plot_sampler_path(
    log_prob: Callable[[jax.Array], jax.Array],
    positions: jax.Array,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    position_label: str | None = "Chain position",
    show_path: bool = True,
) -> Figure:
    """Plot a 2D sampler path over the target's log-density contours.

    The first row of positions is the starting point. Pass the same axis
    limits for each sampler to compare their paths against the same contours.
    Positions after the start are marked and labeled with position_label.
    Pass None to hide those markers or show_path=False to hide connecting lines.
    """
    # setup plot and draw contours
    figure, ax = plt.subplots(figsize=(6, 5.7), layout="constrained")
    _draw_target_contours(ax, log_prob, xlim=xlim, ylim=ylim)

    # Draw orange parameter path
    positions = jax.device_get(positions)
    if show_path:
        ax.plot(
            positions[:, 0], positions[:, 1], color="#B94C20", linewidth=1.5, alpha=0.7
        )
    # Mark the start
    ax.scatter(
        *positions[0], color="#253A54", edgecolor="white", zorder=3, label="Start"
    )
    if position_label is not None:
        ax.scatter(
            *positions[1:].T, color="#B94C20", s=10, alpha=1.0, label=position_label
        )
    # Set axis limits
    ax.set(
        xlim=xlim, ylim=ylim, aspect="equal", xlabel=r"$\theta_1$", ylabel=r"$\theta_2$"
    )
    ax.legend(loc="upper left", frameon=False)
    return figure


def plot_leapfrog_path(
    ax: Axes,
    trajectory: jax.Array,
    *,
    label: str | None = None,
    selected_position: jax.Array | None = None,
) -> None:
    """Overlay a 2D leapfrog trajectory and optionally mark its selected position."""
    trajectory = jax.device_get(trajectory)
    ax.plot(
        *trajectory.T,
        color="#176D68",
        marker="o",
        markersize=3.5,
        zorder=2.5,
        label=label,
    )
    if selected_position is not None:
        ax.scatter(
            *jax.device_get(selected_position),
            s=55,
            facecolors="none",
            edgecolors="#B94C20",
            linewidths=1.5,
            zorder=4,
            label="Selected position",
        )
    if label is not None or selected_position is not None:
        ax.legend(loc="upper left", frameon=False)


def save_figure(figure: Figure, path: Path) -> None:
    """Save a figure, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


def _draw_target_contours(
    ax: Axes,
    log_prob: Callable[[jax.Array], jax.Array],
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    """Draw the target's log-density contours on an existing Axes."""
    grid = evaluate_target_grid(
        log_prob, np.linspace(*xlim, 200), np.linspace(*ylim, 200)
    )
    ax.contour(
        grid.x,
        grid.y,
        grid.relative_log_density,
        levels=[-8.0, -4.5, -2.0, -0.5],
        colors="#859CB6",
        linewidths=1.2,
        linestyles="solid",
    )


@dataclass
class TargetGrid:
    """Relative log density on a rectangular grid, indexed in (y, x) order."""

    x: np.ndarray
    y: np.ndarray
    relative_log_density: np.ndarray

    def marginal_densities(self) -> tuple[np.ndarray, np.ndarray]:
        """Integrate over the full grid and normalize both curves to unit area."""
        density = np.exp(self.relative_log_density)
        marginal_x = np.trapezoid(density, self.y, axis=0)
        marginal_y = np.trapezoid(density, self.x, axis=1)
        mass = np.trapezoid(marginal_x, self.x)
        return marginal_x / mass, marginal_y / mass


def evaluate_target_grid(
    log_prob: Callable[[jax.Array], jax.Array], x: np.ndarray, y: np.ndarray
) -> TargetGrid:
    """Evaluate the scalar target once at each (x, y) pair."""
    x_grid, y_grid = jnp.meshgrid(x, y)
    points = jnp.stack((x_grid.ravel(), y_grid.ravel()), axis=1)
    log_density = jax.vmap(log_prob)(points).reshape(x_grid.shape)
    return TargetGrid(x, y, np.asarray(log_density - log_density.max()))


_TARGET = "#316d92"
_SAMPLE = "#ad481d"
_INK = "#213543"
_DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "banana_density", ["#ffffff", "#e7f2f6", "#b8d7e5", "#76abca"]
)


def _histogram_density(samples: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(samples, bins=edges)
    # Normalize by all draws so clipping the view preserves the density scale.
    return counts / (max(1, len(samples)) * np.diff(edges))


def plot_marginal_distribution(
    ax: Axes,
    samples: np.ndarray,
    coordinates: np.ndarray,
    reference: np.ndarray,
    limits: tuple[float, float],
    *,
    horizontal: bool = False,
    scale_samples: np.ndarray | None = None,
) -> None:
    """Overlay the histogram and target, optionally scaling against the full run."""
    edges = np.linspace(*limits, 33)
    heights = _histogram_density(samples, edges)
    ax.stairs(
        heights,
        edges,
        orientation="horizontal" if horizontal else "vertical",
        fill=True,
        color=_SAMPLE,
        alpha=0.36,
        linewidth=0,
    )
    density_limit = None
    if scale_samples is not None:
        target_peak = reference.max()
        final_peak = _histogram_density(scale_samples, edges).max()
        margin = ax.margins()[0 if horizontal else 1]
        # Keep the target legible even when a short run puts every draw in one bin.
        density_limit = min(
            max(target_peak, final_peak) * (1 + margin), 2 * target_peak
        )
        clipped = heights > density_limit
        if clipped.any():
            centers = (edges[:-1] + edges[1:]) / 2
            marker_density = np.full(np.count_nonzero(clipped), 0.94 * density_limit)
            marker_x, marker_y = centers[clipped], marker_density
            if horizontal:
                marker_x, marker_y = marker_y, marker_x
            ax.scatter(
                marker_x,
                marker_y,
                marker=">" if horizontal else "^",
                color=_SAMPLE,
                s=7,
                linewidths=0,
                zorder=1.5,
            )
    if horizontal:
        ax.plot(reference, coordinates, color=_TARGET, lw=1.5)
        ax.set_xlim(left=0, right=density_limit)
    else:
        ax.plot(coordinates, reference, color=_TARGET, lw=1.5)
        ax.set_ylim(bottom=0, top=density_limit)
    ax.set_axis_off()


def plot_sampler_summary(
    grid: TargetGrid,
    positions: jax.Array,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    title: str | None = None,
    show_path: bool = False,
    show_marginals: bool = True,
    marginal_scale_draws: np.ndarray | None = None,
    x_label_edge_fraction: float | None = None,
    show_latest_draw: bool = True,
    show_start: bool = True,
) -> Figure:
    """Show chain coverage over a shaded target, with optional empirical marginals.

    Pass all draws as marginal_scale_draws to fix the density limits across frames.
    Use x_label_edge_fraction to position the label between the last tick and edge.
    An animation can hide the latest scatter point while overlaying a decision marker.
    Use show_start to control the start marker in the plot while keeping its legend key.
    """
    positions = np.asarray(positions)
    if not len(positions):
        raise ValueError("A coverage figure requires a starting position.")
    draws = positions[1:]

    top_margin = 0.89 if title else 0.94
    if xlim[1] - xlim[0] > ylim[1] - ylim[0]:
        figure, ax = plt.subplots(figsize=(4.45, 3.15), facecolor="white")
        figure.subplots_adjust(left=0.085, right=0.98, bottom=0.17, top=top_margin)
    else:
        figure, ax = plt.subplots(figsize=(3.6, 3.55), facecolor="white")
        figure.subplots_adjust(left=0.13, right=0.98, bottom=0.155, top=top_margin)
    if title:
        figure.suptitle(title, y=0.975, fontsize=11, color=_INK, weight="bold")
    density = np.exp(grid.relative_log_density)
    ax.contourf(
        grid.x, grid.y, density, levels=np.linspace(0, 1, 25), cmap=_DENSITY_CMAP
    )
    ax.contour(
        grid.x,
        grid.y,
        density,
        levels=(0.03, 0.2, 0.55, 0.85),
        colors=_TARGET,
        alpha=0.5,
        linewidths=0.55,
    )
    if show_path:
        ax.plot(*positions.T, color=_SAMPLE, alpha=0.32, lw=0.65)
    history = draws if show_latest_draw else draws[:-1]
    ax.scatter(*history.T, s=6, c=_SAMPLE, linewidths=0, alpha=0.45, zorder=3)
    start_x, start_y = positions[0] if show_start else ([], [])
    start = ax.scatter(
        start_x,
        start_y,
        s=32,
        marker="D",
        c=_INK,
        edgecolors="white",
        linewidths=0.9,
        zorder=4,
        label="Start",
    )
    ax.set(aspect="equal", xlim=xlim, ylim=ylim, ylabel=r"$\theta_2$")
    ax.tick_params(labelsize=8, length=2.5, colors=_INK, pad=2)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ticks = ax.get_xticks()
    last_tick = ticks[ticks <= xlim[1]][-1]
    tick_label = ax.xaxis.get_major_ticks()[0].label1
    label_transform = tick_label.get_transform()
    if x_label_edge_fraction is not None:
        label_x = last_tick + x_label_edge_fraction * (xlim[1] - last_tick)
        alignment = "center"
    else:
        label_x = last_tick
        alignment = "left"
        label_transform += ScaledTranslation(9 / 72, 0, figure.dpi_scale_trans)
    ax.set_xlabel(r"$\theta_1$", fontsize=9, ha=alignment, va=tick_label.get_va())
    ax.xaxis.set_label_coords(label_x, 0, transform=label_transform)
    for spine in ax.spines.values():
        spine.set_color("#aab8bf")
        spine.set_linewidth(0.65)
    if show_marginals:
        divider = make_axes_locatable(ax)
        top = divider.append_axes("top", size="20%", pad=0.06, sharex=ax)
        right = divider.append_axes("right", size="20%", pad=0.06, sharey=ax)
        marginal_x, marginal_y = grid.marginal_densities()
        scale_x, scale_y = (None, None)
        if marginal_scale_draws is not None:
            scale_x, scale_y = np.asarray(marginal_scale_draws).T
        plot_marginal_distribution(
            top, draws[:, 0], grid.x, marginal_x, xlim, scale_samples=scale_x
        )
        plot_marginal_distribution(
            right,
            draws[:, 1],
            grid.y,
            marginal_y,
            ylim,
            horizontal=True,
            scale_samples=scale_y,
        )

    target_key = Line2D([], [], color=_TARGET, lw=1.6, label="Target")
    draws_key = Line2D(
        [],
        [],
        marker="o",
        linestyle="none",
        color=_SAMPLE,
        markersize=4,
        label="1 draw" if len(draws) == 1 else f"{len(draws):,} draws",
    )
    figure.legend(
        handles=[target_key, draws_key, start],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        borderaxespad=0,
        ncols=3,
        frameon=False,
        fontsize=8,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=1.4,
    )
    return figure

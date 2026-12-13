from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_sampler_path(
    log_prob: Callable[[jax.Array], jax.Array],
    positions: jax.Array,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    position_label: str | None = "Chain position",
) -> Figure:
    """Plot a 2D sampler path over the target's log-density contours.

    The first row of positions is the starting point. Pass the same axis
    limits for each sampler to compare their paths against the same contours.
    Positions after the start are marked and labeled with position_label.
    Pass None to hide those markers.
    """
    # setup plot and draw contours
    figure, ax = plt.subplots(figsize=(6, 5.7), layout="constrained")
    _draw_target_contours(ax, log_prob, xlim=xlim, ylim=ylim)

    # Draw orange parameter path
    positions = jax.device_get(positions)
    ax.plot(positions[:, 0], positions[:, 1], color="#B94C20", linewidth=1.5, alpha=0.7)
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
    # Define the resolution of x,y grid 200x200 = 40k locations
    x = jnp.linspace(*xlim, 200)
    y = jnp.linspace(*ylim, 200)
    x_grid, y_grid = jnp.meshgrid(x, y)
    grid_points = jnp.stack((x_grid.ravel(), y_grid.ravel()), axis=1)

    # Evaluate log_density for each point on the grid
    log_density = jax.vmap(log_prob)(grid_points).reshape(x_grid.shape)

    # get contours at fixed log-density drops from the grid maximum.
    relative_log_density = log_density - log_density.max()
    x_grid, y_grid, relative_log_density = jax.device_get(
        (x_grid, y_grid, relative_log_density)
    )

    # Draw contours
    ax.contour(
        x_grid,
        y_grid,
        relative_log_density,
        levels=[-8.0, -4.5, -2.0, -0.5],
        colors="#859CB6",
        linewidths=1.2,
        linestyles="solid",
    )

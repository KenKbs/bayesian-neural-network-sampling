import logging
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from sampling_based_inference.samplers.hamiltonian import run_hmc
from sampling_based_inference.samplers.langevin import (
    run_adjusted_langevin,
    run_unadjusted_langevin,
)
from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.samplers.nuts import run_nuts
from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.visualization import (
    evaluate_target_grid,
    plot_leapfrog_path,
    plot_sampler_path,
    plot_sampler_summary,
    save_figure,
)

logger = logging.getLogger(__name__)


def run_mh_demo(
    log_prob: Callable[[jax.Array], jax.Array],
    initial_theta: jax.Array,
    *,
    step_size: float,
    num_steps: int,
    axis_limits: tuple[float, float],
    output_path: Path,
) -> None:
    """Run the random-walk Metropolis–Hastings demo and save its path figure.

    Log the number of recorded positions, how many proposals were accepted,
    and the mean acceptance probability when proposals are made.

    Args:
        log_prob: Target log density returning a scalar at a 2D position.
        initial_theta: Starting position with two coordinates.
        step_size: Standard deviation of the Gaussian proposal noise.
        num_steps: Number of proposals to make.
        axis_limits: Lower and upper bounds to use on both plot axes.
        output_path: Destination for the figure, including its file extension.
    """
    # Run MH
    positions, accepted, probabilities = run_mh(
        initial_theta=initial_theta,
        log_prob=log_prob,
        step_size=step_size,
        num_steps=num_steps,
        rng_key=jax.random.key(42),
    )

    # logging
    logger.info(
        f"Recorded {positions.shape[0]} positions including the starting point."
    )
    logger.info(f"Accepted {int(accepted.sum())} of {accepted.size} proposals.")
    if probabilities.size:
        logger.info(f"Mean acceptance probability: {float(probabilities.mean()):.1%}")

    # Plot MH
    figure = plot_sampler_path(log_prob, positions, xlim=axis_limits, ylim=axis_limits)
    figure.suptitle("Random-walk Metropolis–Hastings")

    # Save plot
    _save_demo(figure, output_path)


def run_ula_demo(
    log_prob: Callable[[jax.Array], jax.Array],
    initial_theta: jax.Array,
    *,
    step_size: float,
    num_steps: int,
    axis_limits: tuple[float, float],
    output_path: Path,
) -> None:
    """Run unadjusted Langevin and save its path figure."""
    positions = run_unadjusted_langevin(
        initial_theta=initial_theta,
        log_prob=log_prob,
        step_size=step_size,
        num_steps=num_steps,
        rng_key=jax.random.key(42),
    )
    logger.info(f"ULA recorded {positions.shape[0]} positions including the start.")

    figure = plot_sampler_path(log_prob, positions, xlim=axis_limits, ylim=axis_limits)
    figure.suptitle("Unadjusted Langevin algorithm (ULA)")
    _save_demo(figure, output_path)


def run_mala_demo(
    log_prob: Callable[[jax.Array], jax.Array],
    initial_theta: jax.Array,
    *,
    step_size: float,
    num_steps: int,
    axis_limits: tuple[float, float],
    output_path: Path,
) -> None:
    """Run Metropolis-adjusted Langevin and save its path figure."""
    positions, accepted, probabilities = run_adjusted_langevin(
        initial_theta=initial_theta,
        log_prob=log_prob,
        step_size=step_size,
        num_steps=num_steps,
        rng_key=jax.random.key(42),
    )
    logger.info(f"MALA recorded {positions.shape[0]} positions including the start.")
    logger.info(f"MALA accepted {int(accepted.sum())} of {accepted.size} proposals.")
    logger.info(f"Mean MALA acceptance probability: {float(probabilities.mean()):.1%}")

    figure = plot_sampler_path(log_prob, positions, xlim=axis_limits, ylim=axis_limits)
    figure.suptitle("Metropolis-adjusted Langevin algorithm (MALA)")
    _save_demo(figure, output_path)


def run_hmc_demo(
    log_prob: Callable[[jax.Array], jax.Array],
    initial_theta: jax.Array,
    *,
    step_size: float,
    num_steps: int,
    num_integration_steps: int,
    axis_limits: tuple[float, float],
    output_path: Path,
) -> None:
    """Run HMC and plot the chain with one proposal's leapfrog trajectory."""
    # Run HMC
    positions, accepted, probabilities, trajectories = run_hmc(
        initial_theta=initial_theta,
        log_prob=log_prob,
        step_size=step_size,
        num_steps=num_steps,
        num_integration_steps=num_integration_steps,
        rng_key=jax.random.key(42),
        record_trajectories=True,
    )
    logger.info(f"HMC recorded {positions.shape[0]} positions including the start.")
    logger.info(f"HMC accepted {int(accepted.sum())} of {accepted.size} proposals.")
    if probabilities.size:
        logger.info(
            f"Mean HMC acceptance probability: {float(probabilities.mean()):.1%}"
        )

    # Plot sampler path
    figure = plot_sampler_path(
        log_prob,
        positions,
        xlim=axis_limits,
        ylim=axis_limits,
        position_label="HMC chain position",
    )

    # Plot one leapfrog trajectory
    trajectory_index = 0  # Could change that later to visualize different trajectories!
    if trajectories is not None:
        outcome = "accepted" if bool(accepted[trajectory_index]) else "rejected"
        plot_leapfrog_path(
            figure.axes[0],
            trajectories[trajectory_index],
            label=f"Leapfrog trajectory {trajectory_index + 1} ({outcome})",
        )
    figure.suptitle("Hamiltonian Monte Carlo (HMC)")
    _save_demo(figure, output_path)


def run_nuts_demo(
    log_prob: Callable[[jax.Array], jax.Array],
    initial_theta: jax.Array,
    *,
    step_size: float,
    num_steps: int,
    max_tree_depth: int,
    axis_limits: tuple[float, float],
    output_path: Path,
) -> None:
    """Run NUTS and show one leapfrog trajectory with its selected position."""
    positions, trajectories = run_nuts(
        initial_theta=initial_theta,
        log_prob=log_prob,
        step_size=step_size,
        num_steps=num_steps,
        max_tree_depth=max_tree_depth,
        rng_key=jax.random.key(42),
        record_trajectories=True,
    )
    logger.info(f"NUTS recorded {positions.shape[0]} positions including the start.")

    figure = plot_sampler_path(
        log_prob,
        positions,
        xlim=axis_limits,
        ylim=axis_limits,
        position_label="NUTS chain position",
    )
    trajectory_index = 0
    if trajectories is not None:
        leapfrog_counts = [trajectory.shape[0] - 1 for trajectory in trajectories]
        logger.info(
            f"NUTS took {min(leapfrog_counts)}–{max(leapfrog_counts)} leapfrog steps "
            "per transition."
        )
        plot_leapfrog_path(
            figure.axes[0],
            trajectories[trajectory_index],
            label=f"Leapfrog trajectory {trajectory_index + 1}",
            selected_position=positions[trajectory_index + 1],
        )
    figure.suptitle("No-U-Turn Sampler (NUTS)")
    _save_demo(figure, output_path)


def run_banana_mh_summary(output_dir: Path) -> None:
    """Render two views of the same off-mode random-walk MH chain."""
    positions, accepted, _ = run_mh(
        initial_theta=jnp.array([-2.0, -0.5]),
        log_prob=banana_log_prob,
        step_size=1.0,
        num_steps=1000,
        rng_key=jax.random.key(42),
    )
    logger.info("Banana MH summary: accepted %d of %d.", accepted.sum(), accepted.size)

    # Cover six standard deviations in x and the downward-curving left/right tails
    # in y. Both marginal integrals use this larger grid before the plot is cropped.
    grid = evaluate_target_grid(
        banana_log_prob, np.linspace(-12, 12, 601), np.linspace(-36, 8, 1101)
    )
    for show_marginals, filename in (
        (False, "mh_banana_summary.pdf"),
        (True, "mh_banana_summary_marginals.pdf"),
    ):
        figure = plot_sampler_summary(
            grid,
            positions,
            xlim=(-6, 6),
            ylim=(-6, 6),
            title="Random-walk MH on the banana target",
            show_marginals=show_marginals,
        )
        _save_demo(figure, output_dir / filename)


def _save_demo(figure: Figure, path: Path) -> None:
    try:
        save_figure(figure, path)
    finally:
        plt.close(figure)
    logger.info("Saved %s", path)

import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp

from sampling_based_inference.samplers.hamiltonian import run_hmc
from sampling_based_inference.samplers.langevin import (
    run_adjusted_langevin,
    run_unadjusted_langevin,
)
from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.samplers.nuts import run_nuts
from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.targets.gaussian_mixture import gaussian_mixture_log_prob
from sampling_based_inference.visualization import (
    plot_leapfrog_path,
    plot_sampler_path,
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
    save_figure(figure, output_path)
    logger.info(f"Saved {output_path}")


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
    save_figure(figure, output_path)
    logger.info(f"Saved {output_path}")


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
    save_figure(figure, output_path)
    logger.info(f"Saved {output_path}")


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
    save_figure(figure, output_path)
    logger.info(f"Saved {output_path}")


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
    save_figure(figure, output_path)
    logger.info(f"Saved {output_path}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Define problem
    means = jnp.array([[0.0, 0.0]])
    covariance = jnp.array([[[1.0, 0.9], [0.9, 1.0]]])

    # Define starting point
    initial_theta = jnp.array([-2.0, -2.0])

    # Define Axis plot limits
    axis_limits = (-4.25, 4.25)

    # Bind the mixture parameters so the sampler can call log_prob(theta).
    log_prob = partial(gaussian_mixture_log_prob, means=means, covariance=covariance)

    banana_initial_theta = jnp.array([0.0, 1.2])
    banana_axis_limits = (-6.0, 6.0)

    # Get output path
    output_dir = Path(__file__).resolve().parent / "outputs"

    run_mh_demo(
        log_prob,
        initial_theta,
        step_size=0.5,
        num_steps=100,
        axis_limits=axis_limits,
        output_path=output_dir / "mh_path.pdf",
    )
    run_mh_demo(
        banana_log_prob,
        banana_initial_theta,
        step_size=1.0,
        num_steps=100,
        axis_limits=banana_axis_limits,
        output_path=output_dir / "mh_banana_path.pdf",
    )

    langevin_step_size = 0.1
    langevin_num_steps = 100
    run_ula_demo(
        log_prob,
        initial_theta,
        step_size=langevin_step_size,
        num_steps=langevin_num_steps,
        axis_limits=axis_limits,
        output_path=output_dir / "ula_path.pdf",
    )
    run_ula_demo(
        banana_log_prob,
        banana_initial_theta,
        step_size=langevin_step_size,
        num_steps=langevin_num_steps,
        axis_limits=banana_axis_limits,
        output_path=output_dir / "ula_banana_path.pdf",
    )
    run_mala_demo(
        log_prob,
        initial_theta,
        step_size=langevin_step_size,
        num_steps=langevin_num_steps,
        axis_limits=axis_limits,
        output_path=output_dir / "mala_path.pdf",
    )
    run_mala_demo(
        banana_log_prob,
        banana_initial_theta,
        step_size=langevin_step_size,
        num_steps=langevin_num_steps,
        axis_limits=banana_axis_limits,
        output_path=output_dir / "mala_banana_path.pdf",
    )
    run_hmc_demo(
        log_prob,
        initial_theta,
        step_size=0.1,
        num_steps=100,
        num_integration_steps=8,
        axis_limits=axis_limits,
        output_path=output_dir / "hmc_path.pdf",
    )
    run_hmc_demo(
        banana_log_prob,
        banana_initial_theta,
        step_size=0.1,
        num_steps=100,
        num_integration_steps=8,
        axis_limits=banana_axis_limits,
        output_path=output_dir / "hmc_banana_path.pdf",
    )
    run_nuts_demo(
        log_prob,
        initial_theta,
        step_size=0.1,
        num_steps=100,
        max_tree_depth=6,
        axis_limits=axis_limits,
        output_path=output_dir / "nuts_path.pdf",
    )
    run_nuts_demo(
        banana_log_prob,
        banana_initial_theta,
        step_size=0.1,
        num_steps=100,
        max_tree_depth=6,
        axis_limits=(-7.0, 6.0),
        output_path=output_dir / "nuts_banana_path.pdf",
    )


if __name__ == "__main__":
    main()

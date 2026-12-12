import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp

from sampling_based_inference.samplers.hamiltonian import leapfrog_step, run_hmc
from sampling_based_inference.samplers.langevin import (
    run_adjusted_langevin,
    run_unadjusted_langevin,
)
from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.targets.gaussian_mixture import gaussian_mixture_log_prob
from sampling_based_inference.visualization import plot_sampler_path, save_figure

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
    """Run HMC and plot the chain with its first proposal's leapfrog trajectory."""
    rng_key = jax.random.key(42)
    positions, accepted, probabilities = run_hmc(
        initial_theta=initial_theta,
        log_prob=log_prob,
        step_size=step_size,
        num_steps=num_steps,
        num_integration_steps=num_integration_steps,
        rng_key=rng_key,
    )
    logger.info(f"HMC recorded {positions.shape[0]} positions including the start.")
    logger.info(f"HMC accepted {int(accepted.sum())} of {accepted.size} proposals.")
    if probabilities.size:
        logger.info(
            f"Mean HMC acceptance probability: {float(probabilities.mean()):.1%}"
        )

    figure = plot_sampler_path(log_prob, positions, xlim=axis_limits, ylim=axis_limits)
    ax = figure.axes[0]
    chain_positions = jax.device_get(positions[1:])
    ax.scatter(*chain_positions.T, color="#B94C20", s=10, label="HMC chain position")

    if accepted.size:
        # Replay the first momentum draw using the splits in run_hmc and hmc_step.
        _, first_step_key = jax.random.split(rng_key)
        momentum_key, _ = jax.random.split(first_step_key)
        theta = initial_theta
        momentum = jax.random.normal(momentum_key, shape=theta.shape, dtype=theta.dtype)
        gradient = jax.grad(log_prob)(theta)
        leapfrog_positions = [theta]
        for _ in range(num_integration_steps):
            theta, momentum, gradient = leapfrog_step(
                theta, momentum, gradient, log_prob, step_size
            )
            leapfrog_positions.append(theta)

        trajectory = jax.device_get(jnp.stack(leapfrog_positions))
        outcome = "accepted" if bool(accepted[0]) else "rejected"
        ax.plot(
            *trajectory.T,
            color="#176D68",
            marker="o",
            markersize=3.5,
            zorder=2.5,
            label=f"First leapfrog trajectory ({outcome})",
        )
    ax.legend(loc="upper left", frameon=False)
    figure.suptitle("Hamiltonian Monte Carlo (HMC)")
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
    run_mala_demo(
        log_prob,
        initial_theta,
        step_size=langevin_step_size,
        num_steps=langevin_num_steps,
        axis_limits=axis_limits,
        output_path=output_dir / "mala_path.pdf",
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


if __name__ == "__main__":
    main()

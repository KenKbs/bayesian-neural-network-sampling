import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp

from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.targets.gaussian_mixture import gaussian_mixture_log_prob
from sampling_based_inference.visualization import plot_sampler_path, save_figure

logger = logging.getLogger(__name__)


def run_mh_demo(
    log_prob: Callable[[jax.Array], jax.Array],
    initial_theta: jax.Array,
    *,
    axis_limits: tuple[float, float],
    output_path: Path,
) -> None:
    """Run the random-walk Metropolis–Hastings demo and save its path figure.

    Log the number of recorded positions, how many proposals were accepted,
    and the mean acceptance probability.

    Args:
        log_prob: Target log density returning a scalar at a 2D position.
        initial_theta: Starting position with two coordinates.
        axis_limits: Lower and upper bounds to use on both plot axes.
        output_path: Destination for the figure, including its file extension.
    """
    # Run MH
    positions, accepted, probabilities = run_mh(
        initial_theta=initial_theta,
        log_prob=log_prob,
        step_size=0.5,
        num_steps=100,
        rng_key=jax.random.key(42),
    )

    # logging
    logger.info(f"Recorded {positions.shape[0]} positions including the starting point.")
    logger.info(f"Accepted {int(accepted.sum())} of {accepted.size} proposals.")
    logger.info(f"Mean acceptance probability: {float(probabilities.mean()):.1%}")

    # Plot MH
    figure = plot_sampler_path(log_prob, positions, xlim=axis_limits, ylim=axis_limits)
    figure.suptitle("Random-walk Metropolis–Hastings")

    # Save plot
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
        axis_limits=axis_limits,
        output_path=output_dir / "mh_path.pdf",
    )


if __name__ == "__main__":
    main()

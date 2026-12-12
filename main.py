from functools import partial

import jax
import jax.numpy as jnp

from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.targets.gaussian_mixture import gaussian_mixture_log_prob


def main() -> None:
    # Define problem
    means = jnp.array([[0.0, 0.0]])
    covariance = jnp.array([[[1.0, 0.9], [0.9, 1.0]]])

    # Define partial log_prob eval function to meet simplified fuction call signature
    log_prob = partial(gaussian_mixture_log_prob, means=means, covariance=covariance)

    # Run MH 
    positions, accepted, probabilities = run_mh(
        initial_theta=jnp.array([-2.0, -2.0]),
        log_prob=log_prob,
        step_size=0.5,
        num_steps=100,
        rng_key=jax.random.key(42),
    )

    print(f"Recorded {positions.shape[0]} positions including the starting point.")
    print(f"Accepted {int(accepted.sum())} of {accepted.size} proposals.")
    print(f"Mean acceptance probability: {float(probabilities.mean()):.1%}")


if __name__ == "__main__":
    main()

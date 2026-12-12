from collections.abc import Callable

import jax
import jax.numpy as jnp


def hamiltonian(
    theta: jax.Array,
    momentum: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Compute the total energy for an identity mass matrix.

    Args:
        theta: Current position as a floating-point array.
        momentum: Current momentum with the same shape as theta.
        log_prob: Target log density returning a scalar at a given position.

    Returns:
        The scalar sum of potential energy and kinetic energy.
    """
    potential_energy = -log_prob(theta)
    kinetic_energy = 0.5 * jnp.sum(momentum**2)
    return potential_energy + kinetic_energy


def leapfrog_step(
    theta: jax.Array,
    momentum: jax.Array,
    gradient: jax.Array,
    log_prob: Callable[[jax.Array], jax.Array],
    step_size: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Take one deterministic leapfrog step for an identity mass matrix.
    pass in gradient at current position, so we have a more efficient implementation
    and don't evaluate the same gradient twice for consecutive leapfrog steps.

    Args:
        theta: Current position as a floating-point array.
        momentum: Current momentum with the same shape as theta.
        gradient: Gradient of the target log density at the current position.
        log_prob: Target log density returning a differentiable scalar.
        step_size: Signed integration step size.

    Returns:
        The updated position, momentum, and gradient at the updated position.
        Pass this gradient to the next leapfrog step to reuse it.
    """
    # Take a half step in momentum using the gradient at the current position.
    momentum = momentum + 0.5 * step_size * gradient
    # Take a full step in position using the half-step momentum.
    theta = theta + step_size * momentum
    # Evaluate the gradient at the new position.
    gradient = jax.grad(log_prob)(theta)
    # Finish the momentum step using the gradient at the new position.
    momentum = momentum + 0.5 * step_size * gradient
    return theta, momentum, gradient

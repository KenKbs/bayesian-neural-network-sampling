import jax
import jax.numpy as jnp
from jax.scipy.stats import multivariate_normal


def banana_log_prob(theta: jax.Array) -> jax.Array:
    """Evaluate Chi Feng's two-dimensional banana log density at theta.

    The inverse warp from theta to Gaussian coordinates has determinant one,
    so the Gaussian log density needs no Jacobian correction.
    See https://raw.githubusercontent.com/chi-feng/mcmc-demo/master/main/MCMC.js.
    """
    x, y = theta
    scale = 2.0
    curvature = 0.2
    gaussian_theta = jnp.stack((x / scale, scale * (y + curvature * (x**2 + scale**2))))
    mean = jnp.array([0.0, 4.0], dtype=gaussian_theta.dtype)
    covariance = jnp.array([[1.0, 0.5], [0.5, 1.0]], dtype=gaussian_theta.dtype)
    return multivariate_normal.logpdf(gaussian_theta, mean, covariance)

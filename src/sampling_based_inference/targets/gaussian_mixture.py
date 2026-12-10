import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.scipy.stats import multivariate_normal


def gaussian_mixture_log_prob(
    theta: jax.Array,
    means: jax.Array,
    covariance: jax.Array,
) -> jax.Array:
    """Evaluate an equally weighted Gaussian mixture log-density.

    Args:
        theta: Parameter vector of shape (d,).
        means: Component means of shape (K, d).
        covariance: Positive-definite component covariance matrices of shape
            (K, d, d).
        K = number of gaussians
        d = dimensionality of the gaussians

    Returns:
        Scalar log-density evaluated at theta.
    """
    k, d = means.shape
    assert theta.shape == (d,)
    assert covariance.shape == (k, d, d)

    component_log_probs = jax.vmap(multivariate_normal.logpdf, in_axes=(None, 0, 0))(
        theta, means, covariance
    )

    return logsumexp(component_log_probs) - jnp.log(k)

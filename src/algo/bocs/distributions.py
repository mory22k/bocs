"""Distribution sampling utilities."""

import numpy as np


def sample_inverse_gamma(
    concentration: float | np.ndarray,
    rate: float | np.ndarray,
) -> float | np.ndarray:
    """Sample from an inverse-gamma distribution using NumPy.

    Args:
        concentration (float | np.ndarray): Positive shape parameter.
        rate (float | np.ndarray): Positive rate parameter.

    Returns:
        float | np.ndarray: A sample from InverseGamma(concentration, rate).
    """
    concentration = np.asarray(concentration, dtype=np.float64)
    rate = np.asarray(rate, dtype=np.float64)
    if np.any(concentration <= 0):
        raise ValueError("concentration must be positive.")
    if np.any(rate <= 0):
        raise ValueError("rate must be positive.")

    sample = np.asarray(
        1.0 / np.random.gamma(shape=concentration, scale=1.0 / rate),
        dtype=np.float64,
    )
    if sample.ndim == 0:
        return float(sample)
    return sample

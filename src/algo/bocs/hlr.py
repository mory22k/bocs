"""Horseshoe Gibbs Sampler for Bayesian linear regression with horseshoe prior."""

from logging import getLogger
from typing import Optional, cast

import numpy as np
from tqdm import tqdm

from .distributions import sample_inverse_gamma
from .fastmvg import (
    fast_multivariate_gaussian_bcm,
    fast_multivariate_gaussian_rue,
)

logger = getLogger(__name__)

EPSILON = 1e-15


def _sample_inverse_gamma_scalar(
    concentration: float,
    rate: float,
) -> float:
    sample = sample_inverse_gamma(concentration, rate)
    if isinstance(sample, np.ndarray):
        raise ValueError("Expected a scalar inverse-gamma sample.")
    return sample


def _sample_inverse_gamma_array(
    concentration: float | np.ndarray,
    rate: float | np.ndarray,
) -> np.ndarray:
    return np.asarray(sample_inverse_gamma(concentration, rate), dtype=np.float64)


def _sample_beta(
    X: np.ndarray,
    y: np.ndarray,
    XtX: np.ndarray,
    XtY: np.ndarray,
    sigma2: float,
    tau2: float,
    lamb2: np.ndarray,
) -> np.ndarray:
    n, p = X.shape
    if n < p:
        beta_new = fast_multivariate_gaussian_bcm(
            X,
            y,
            tau2 * lamb2,
            sigma2,
        )
    else:
        beta_new = fast_multivariate_gaussian_rue(
            XtX,
            XtY,
            tau2 * lamb2,
            sigma2,
        )
    return beta_new


def _sample_sigma2(
    X: np.ndarray,
    y: np.ndarray,
    tau2: float,
    lamb2: np.ndarray,
    a_sigma: float,
    b_sigma: float,
) -> float:
    n = X.shape[0]

    concentration = a_sigma + n / 2

    XD = lamb2 * tau2 * X
    XDX_In = XD @ X.T + np.eye(n)
    try:
        XDX_In_inv_y = np.linalg.solve(XDX_In, y)
    except np.linalg.LinAlgError:
        logger.warning(
            "Solving linear system failed while sampling sigma2. Using lstsq instead."
        )
        XDX_In_inv_y = np.linalg.lstsq(XDX_In, y, rcond=None)[0]
    rate = b_sigma + y @ XDX_In_inv_y / 2
    return _sample_inverse_gamma_scalar(concentration, rate)


def _sample_lamb2(
    beta: np.ndarray,
    sigma2: float,
    tau2: float,
    current_lamb2: np.ndarray,
) -> np.ndarray:
    concentration = 1.0
    rate = 1.0 + 1.0 / np.maximum(current_lamb2, EPSILON)
    nu = _sample_inverse_gamma_array(concentration, rate)

    concentration = 1.0
    rate = 1.0 / nu + beta**2 / sigma2 / tau2 / 2
    return _sample_inverse_gamma_array(concentration, rate)


def _sample_tau2(
    beta: np.ndarray,
    sigma2: float,
    current_tau2: float,
    lamb2: np.ndarray,
) -> float:
    p = beta.shape[0]

    concentration = 1.0
    rate = 1.0 + 1.0 / max(current_tau2, EPSILON)
    xi = _sample_inverse_gamma_scalar(concentration, rate)

    concentration = (p + 1.0) / 2
    rate = 1.0 / xi + np.sum(beta**2 / lamb2) / sigma2 / 2
    return _sample_inverse_gamma_scalar(concentration, rate)


def _markov_transition(
    X: np.ndarray,
    y: np.ndarray,
    XtX: np.ndarray,
    XtY: np.ndarray,
    beta: np.ndarray,
    sigma2: float,
    tau2: float,
    lamb2: np.ndarray,
    a_sigma: float,
    b_sigma: float,
) -> tuple[np.ndarray, float, float, np.ndarray, bool]:
    is_failed = False
    try:
        tau2_new = _sample_tau2(
            beta,
            sigma2,
            tau2,
            lamb2,
        )
    except ValueError:
        tau2_new = tau2
        logger.warning("Sampling tau2 failed. Using the current value instead.")

    try:
        sigma2_new = _sample_sigma2(
            X,
            y,
            tau2_new,
            lamb2,
            a_sigma=a_sigma,
            b_sigma=b_sigma,
        )
    except ValueError:
        sigma2_new = sigma2
        is_failed = True
        logger.warning("Sampling sigma2 failed. Using the current value instead.")

    beta_new = _sample_beta(
        X,
        y,
        XtX,
        XtY,
        sigma2_new,
        tau2_new,
        lamb2,
    )

    try:
        lamb2_new = _sample_lamb2(
            beta_new,
            sigma2_new,
            tau2_new,
            lamb2,
        )
    except ValueError:
        lamb2_new = lamb2
        is_failed = True
        logger.warning("Sampling lamb2 failed. Using the current value instead.")

    return beta_new, sigma2_new, tau2_new, lamb2_new, is_failed


def _sample_python(
    sampler: "HorseshoeGibbsSampler",
    num_mcs: int = 1000,
    update_parameters: bool = True,
    show_progress_bar: bool = True,
    continue_after_failure: bool = True,
) -> np.ndarray:
    weight = cast(np.ndarray, sampler.params["weight"])
    sigma2 = cast(float, sampler.params["sigma2"])
    tau2 = cast(float, sampler.params["tau2"])
    lamb2 = cast(np.ndarray, sampler.params["lamb2"])
    a_sigma2 = sampler.hyper_params["a_sigma2"]
    b_sigma2 = sampler.hyper_params["b_sigma2"]

    for _ in tqdm(
        range(num_mcs),
        desc="Sampling",
        unit="iteration",
        disable=not show_progress_bar,
    ):
        weight, sigma2, tau2, lamb2, is_failed = _markov_transition(
            sampler.train_X,
            sampler.train_Y,
            sampler.XtX,
            sampler.XtY,
            weight,
            sigma2,
            tau2,
            lamb2,
            a_sigma2,
            b_sigma2,
        )
        if is_failed and not continue_after_failure:
            raise RuntimeError("Sampling failed..")

    if update_parameters:
        sampler.params["weight"] = weight
        sampler.params["sigma2"] = sigma2
        sampler.params["tau2"] = tau2
        sampler.params["lamb2"] = lamb2

    return weight


def _sample(
    sampler: "HorseshoeGibbsSampler",
    num_mcs: int = 1000,
    update_parameters: bool = True,
    show_progress_bar: bool = True,
    continue_after_failure: bool = True,
) -> np.ndarray:
    try:
        from bocs import _rustpy as rust
    except ImportError as exc:
        raise RuntimeError(
            "Rust extension bocs._rustpy is required for HorseshoeGibbsSampler.sample(). "
            "Run `uv run maturin develop` before sampling."
        ) from exc

    _ = show_progress_bar
    weight = np.ascontiguousarray(cast(np.ndarray, sampler.params["weight"]))
    sigma2 = cast(float, sampler.params["sigma2"])
    tau2 = cast(float, sampler.params["tau2"])
    lamb2 = np.ascontiguousarray(cast(np.ndarray, sampler.params["lamb2"]))
    a_sigma2 = sampler.hyper_params["a_sigma2"]
    b_sigma2 = sampler.hyper_params["b_sigma2"]

    weight, sigma2, tau2, lamb2 = rust.horseshoe_gibbs_sample(
        np.ascontiguousarray(sampler.train_X),
        np.ascontiguousarray(sampler.train_Y),
        weight,
        sigma2,
        tau2,
        lamb2,
        a_sigma2,
        b_sigma2,
        num_mcs,
        continue_after_failure,
    )

    weight = np.asarray(weight, dtype=np.float64)
    lamb2 = np.asarray(lamb2, dtype=np.float64)
    if update_parameters:
        sampler.params["weight"] = weight
        sampler.params["sigma2"] = sigma2
        sampler.params["tau2"] = tau2
        sampler.params["lamb2"] = lamb2

    return weight


class HorseshoeGibbsSampler:
    """Horseshoe Gibbs Sampler for Bayesian linear regression with horseshoe prior."""

    def __init__(
        self,
        train_X: np.ndarray,
        train_Y: np.ndarray,
        weight: Optional[np.ndarray] = None,
        sigma2: Optional[float | np.ndarray] = None,
        tau2: Optional[float | np.ndarray] = None,
        lamb2: Optional[np.ndarray] = None,
        a_sigma2: float = 1.0,
        b_sigma2: float = 1.0,
    ) -> None:
        """HorseshoeGibbsSampler(np.ndarray, np.ndarray) -> None.

        Args:
            train_X (np.ndarray): Training data features of shape (batch_size, feature_dim).
            train_Y (np.ndarray): Training data labels of shape (batch_size,).
            weight (np.ndarray): Initial values of the regression coefficients of shape (feature_dim,).
            sigma2 (float | np.ndarray): Initial value of noise variance.
            tau2 (float | np.ndarray): Initial value of global shrinkage parameter.
            lamb2 (np.ndarray): Initial values of local shrinkage parameters of shape (feature_dim,).
            a_sigma2 (float): Shape parameter for the inverse gamma prior of sigma2.
                Defaults to 1.0
            b_sigma2 (float): Scale parameter for the inverse gamma prior of sigma2.
                Defaults to 1.0.
        """
        train_X = np.asarray(train_X, dtype=np.float64)
        train_Y = np.asarray(train_Y, dtype=np.float64).reshape(-1)

        n, p = train_X.shape
        if train_Y.shape[0] != n:
            raise ValueError(
                f"train_Y must have length {n}, but got shape {train_Y.shape}."
            )

        if weight is None:
            weight = np.zeros(p, dtype=np.float64)
        else:
            weight = np.asarray(weight, dtype=np.float64)
        if sigma2 is None:
            sigma2 = 1.0
        else:
            sigma2 = float(np.asarray(sigma2, dtype=np.float64))
        if tau2 is None:
            tau2 = 1.0
        else:
            tau2 = float(np.asarray(tau2, dtype=np.float64))
        if lamb2 is None:
            lamb2 = np.ones(p, dtype=np.float64)
        else:
            lamb2 = np.asarray(lamb2, dtype=np.float64)

        if weight.shape != (p,):
            raise ValueError(f"weight must have shape ({p},), but got {weight.shape}.")
        if lamb2.shape != (p,):
            raise ValueError(f"lamb2 must have shape ({p},), but got {lamb2.shape}.")

        self.train_X = train_X
        self.train_Y = train_Y
        self.params: dict[str, float | np.ndarray] = {
            "weight": weight,
            "sigma2": sigma2,
            "tau2": tau2,
            "lamb2": lamb2,
        }
        self.hyper_params: dict[str, float] = {
            "a_sigma2": a_sigma2,
            "b_sigma2": b_sigma2,
        }

        self.XtX = train_X.T @ train_X
        self.XtY = train_X.T @ train_Y

    def sample_python(
        self,
        num_mcs: int = 1000,
        update_parameters: bool = True,
        show_progress_bar: bool = True,
        continue_after_failure: bool = True,
    ) -> np.ndarray:
        """HorseshoeGibbsSampler.sample() -> np.ndarray.

        Args:
            num_mcs (int): Number of Monte Carlo steps.
            update_parameters (bool): Whether to update the initial parameters of the sampler.
                Defaults to True.
            show_progress_bar (bool): Whether to show a progress bar.
                Defaults to True.
            continue_after_failure (bool): Whether to continue sampling after a failure.
                Defaults to True.

        Returns:
            np.ndarray: Samples of the parameters.
        """
        return _sample_python(
            self,
            num_mcs=num_mcs,
            update_parameters=update_parameters,
            show_progress_bar=show_progress_bar,
            continue_after_failure=continue_after_failure,
        )

    def sample(
        self,
        num_mcs: int = 1000,
        update_parameters: bool = True,
        show_progress_bar: bool = True,
        continue_after_failure: bool = True,
    ) -> np.ndarray:
        """HorseshoeGibbsSampler.sample() -> np.ndarray.

        Args:
            num_mcs (int): Number of Monte Carlo steps.
            update_parameters (bool): Whether to update the initial parameters of the sampler.
                Defaults to True.
            show_progress_bar (bool): Whether to show a progress bar.
                Kept for API compatibility; Rust sampling runs in a single call.
            continue_after_failure (bool): Whether to continue sampling after a failure.
                Defaults to True.

        Returns:
            np.ndarray: Samples of the parameters.
        """
        return _sample(
            self,
            num_mcs=num_mcs,
            update_parameters=update_parameters,
            show_progress_bar=show_progress_bar,
            continue_after_failure=continue_after_failure,
        )

"""Fast multivariate Gaussian posterior sampling."""

import logging
from math import prod
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)

EPSILON = 1e-15


def fast_multivariate_gaussian_bcm(
    X: np.ndarray,
    y: np.ndarray,
    D_diag: np.ndarray,
    sigma2: float | np.ndarray,
    size: Tuple[int, ...] = (),
) -> np.ndarray:
    r"""Sample a Gaussian posterior using Bhattacharya et al.'s algorithm.

    This draws theta from
        p(theta | X, y, D, sigma) = N(A^{-1} X^T y, sigma^2 A^{-1}),
        A = X^T X + diag(D)^{-1}.

    Args:
        X (np.ndarray): Design matrix of shape (n, p).
        y (np.ndarray): Target vector of shape (n,).
        D_diag (np.ndarray): Diagonal of prior precision matrix D, shape (p,).
        sigma2 (float | np.ndarray): Noise variance (scalar).
        size (Tuple[int, ...], optional): Desired output shape. Defaults to ().

    Returns:
        np.ndarray: Sampled parameter vector of shape (size + (p,)).

    References:
        [1] A. Bhattacharya, A. Chakraborty, and B. K. Mallick, Fast sampling with Gaussian scale-mixture priors in high-dimensional regression, Biometrika 103, 985 (2016).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    D_diag = np.asarray(D_diag, dtype=np.float64)
    sigma = float(np.sqrt(np.asarray(sigma2, dtype=np.float64)))

    n, p = X.shape
    XD = D_diag * X
    lhs = XD @ X.T + np.eye(n)

    if not size:
        u = np.random.standard_normal(size=p) * sigma * np.sqrt(D_diag)
        v = np.random.standard_normal(size=n) * sigma
        rhs = y - X @ u - v
        try:
            sol = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            logger.warning(
                "Solving linear system failed in BCM sampler. "
                "Using least squares instead."
            )
            sol = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        return u + XD.T @ sol

    sample_size = prod(size)
    u = np.random.standard_normal(size=(sample_size, p)) * sigma * np.sqrt(D_diag)
    v = np.random.standard_normal(size=(sample_size, n)) * sigma
    rhs = y[None, :] - u @ X.T - v
    try:
        sol = np.linalg.solve(lhs, rhs.T).T
    except np.linalg.LinAlgError:
        logger.warning("np.linalg.solve failed in BCM sampler; falling back to lstsq.")
        sol = np.linalg.lstsq(lhs, rhs.T, rcond=None)[0].T

    theta = u + sol @ XD
    return theta.reshape(size + (p,))


def fast_multivariate_gaussian_rue(
    XtX: np.ndarray,
    Xty: np.ndarray,
    D_diag: np.ndarray,
    sigma2: float | np.ndarray,
    size: Tuple[int, ...] = (),
) -> np.ndarray:
    """Sample a Gaussian posterior using Rue's algorithm.

    This draws theta from
        p(theta | X, y, D, sigma) = N(A^{-1} X^T y, sigma^2 A^{-1}),
        A = X^T X + diag(D)^{-1}.

    Args:
        XtX (np.ndarray): X^T X matrix of shape (p, p).
        Xty (np.ndarray): X^T y vector of shape (p,).
        D_diag (np.ndarray): Diagonal of prior precision matrix D, shape (p,).
        sigma2 (float | np.ndarray): Noise variance (scalar).
        size (Tuple[int, ...], optional): Desired output shape. Defaults to ().

    Returns:
        np.ndarray: Sampled parameter vector of shape (size + (p,)).

    References:
        [1] H. Rue, Fast sampling of Gaussian Markov random fields, J. R. Stat. Soc. Series B Stat. Methodol. 63, 325 (2001).
    """
    XtX = np.asarray(XtX, dtype=np.float64)
    Xty = np.asarray(Xty, dtype=np.float64)
    D_diag = np.asarray(D_diag, dtype=np.float64)
    sigma2 = float(np.asarray(sigma2, dtype=np.float64))

    p = XtX.shape[0]
    XtX_ = XtX / sigma2
    Xty_ = Xty / sigma2
    D_diag_ = D_diag * sigma2
    D_inv_ = np.diag(1.0 / D_diag_)
    try:
        L = np.linalg.cholesky(XtX_ + D_inv_)
    except np.linalg.LinAlgError:
        matrix = XtX_ + D_inv_
        symmetric_matrix = (matrix + matrix.T) / 2.0
        max_eig = np.max(np.linalg.eigvalsh(symmetric_matrix))
        L = np.linalg.cholesky(
            symmetric_matrix + max_eig * EPSILON * np.eye(symmetric_matrix.shape[0])
        )

    v = np.linalg.solve(L, Xty_)
    mean = np.linalg.solve(L.T, v)

    if not size:
        z = np.random.standard_normal(size=p)
        w = np.linalg.solve(L.T, z)
        return mean + w

    sample_size = prod(size)
    z = np.random.standard_normal(size=(sample_size, p))
    w = np.linalg.solve(L.T, z.T).T
    theta = mean[None, :] + w
    return theta.reshape(size + (p,))

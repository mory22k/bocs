"""Fast multivariate Gaussian posterior sampling."""

import logging
from math import prod
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)

EPSILON = 1e-15


class FastMultivariateGaussianMixtureBCM:
    r"""Sampler for Gaussian posterior of parameters using [1].

    This class implements fast sampling of theta from
        p(theta | X, y, D, sigma),
    where
        p(theta | X, y, D, sigma) = N(A^{-1} X^T y, sigma^2 A^{-1}),
        A = X^T X + diag(D)^{-1}.

    References:
        [1] A. Bhattacharya, A. Chakraborty, and B. K. Mallick, Fast sampling with Gaussian scale-mixture priors in high-dimensional regression, Biometrika 103, 985 (2016).
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        D_diag: np.ndarray,
        sigma2: float | np.ndarray,
    ) -> None:
        """Initialize the FastMultivariateGaussianMixtureBCM sampler.

        Args:
            X (np.ndarray): Design matrix of shape (n, p).
            y (np.ndarray): Target vector of shape (n,).
            D_diag (np.ndarray): Diagonal of prior precision matrix D, shape (p,).
            sigma2 (float | np.ndarray): Noise variance (scalar).
        """
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.D_diag = np.asarray(D_diag, dtype=np.float64)
        self.sigma = float(np.sqrt(np.asarray(sigma2, dtype=np.float64)))
        self.n, self.p = self.X.shape
        self.XD = self.D_diag * self.X
        self.lhs = self.XD @ self.X.T + np.eye(self.n)

    def _sample_single(self) -> np.ndarray:
        """Draw a sample from the Gaussian posterior.

        Returns:
            np.ndarray: Sampled parameter vector of shape (p,).
        """
        u = (
            np.random.standard_normal(size=self.p)
            * self.sigma
            * np.sqrt(self.D_diag)
        )
        v = np.random.standard_normal(size=self.n) * self.sigma

        lhs = self.lhs
        rhs = self.y - self.X @ u - v
        try:
            sol = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            logger.warning(
                "Solving linear system failed in FastMultivariateGaussianMixtureBCM. "
                "Using least squares instead."
            )
            sol = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

        theta: np.ndarray = u + self.XD.T @ sol
        return theta

    def sample(self, size: Tuple[int, ...] = ()) -> np.ndarray:
        """Draw samples from the Gaussian posterior.

        Args:
            size (Tuple[int, ...], optional): Desired output shape. Defaults to ().

        Returns:
            np.ndarray: Sampled parameter vector of shape (size + (p,)).
        """
        if not size:
            return self._sample_single()

        sample_size = prod(size)

        # u: (sample_size, p)
        # v: (sample_size, n)
        u = (
            np.random.standard_normal(size=(sample_size, self.p))
            * self.sigma
            * np.sqrt(self.D_diag)
        )
        v = np.random.standard_normal(size=(sample_size, self.n)) * self.sigma

        # lhs: (n, n)
        # rhs: (sample_size, n)
        rhs = (
            self.y[None, :]  # (1, n)
            - u @ self.X.T  # (sample_size, n)
            - v  # (sample_size, n)
        )

        # sol: (sample_size, n)
        try:
            sol = np.linalg.solve(self.lhs, rhs.T).T
        except np.linalg.LinAlgError:
            logger.warning(
                "np.linalg.solve failed in batched sample; falling back to lstsq."
            )
            sol = np.linalg.lstsq(self.lhs, rhs.T, rcond=None)[0].T

        # theta: (sample_size, p)
        theta: np.ndarray = (
            u  # (sample_size, p)
            + sol @ self.XD  # (sample_size, p)
        )
        return theta.reshape(size + (self.p,))


class FastMultivariateGaussianMixtureRue:
    """Sampler for Gaussian posterior using Rue's algorithm [1].

    This class implements fast sampling of theta from
        p(theta | X, y, D, sigma),
    where
        p(theta | X, y, D, sigma) = N(A^{-1} X^T y, sigma^2 A^{-1}),
        A = X^T X + diag(D)^{-1}.

    References:
        [1] H. Rue, Fast sampling of Gaussian Markov random fields, J. R. Stat. Soc. Series B Stat. Methodol. 63, 325 (2001).
    """

    def __init__(
        self,
        XtX: np.ndarray,
        Xty: np.ndarray,
        D_diag: np.ndarray,
        sigma2: float | np.ndarray,
    ) -> None:
        """Initialize the FastMultivariateGaussianMixtureRue sampler.

        Args:
            XtX (np.ndarray): X^T X matrix of shape (p, p).
            Xty (np.ndarray): X^T y vector of shape (p,).
            D_diag (np.ndarray): Diagonal of prior precision matrix D, shape (p,).
            sigma2 (float | np.ndarray): Noise variance (scalar).
        """
        self.p = XtX.shape[0]

        XtX = np.asarray(XtX, dtype=np.float64)
        Xty = np.asarray(Xty, dtype=np.float64)
        D_diag = np.asarray(D_diag, dtype=np.float64)
        sigma2 = float(np.asarray(sigma2, dtype=np.float64))

        XtX_ = XtX / sigma2
        Xty_ = Xty / sigma2
        D_diag_ = D_diag * sigma2
        D_diag_inv_ = 1.0 / D_diag_
        D_inv_ = np.diag(D_diag_inv_)
        try:
            L = np.linalg.cholesky(XtX_ + D_inv_)
        except np.linalg.LinAlgError:
            _M = XtX_ + D_inv_
            _S = (_M + _M.T) / 2.0
            _max_eig_S = np.max(np.linalg.eigvalsh(_S))
            L = np.linalg.cholesky(
                _S + _max_eig_S * EPSILON * np.eye(_S.shape[0])
            )
        self.L: np.ndarray = L
        self.v: np.ndarray = np.linalg.solve(self.L, Xty_)
        self.m: np.ndarray = np.linalg.solve(self.L.T, self.v)

    def _sample_single(self) -> np.ndarray:
        """Draw a sample from the Gaussian posterior.

        Returns:
            np.ndarray: Sampled parameter vector of shape (p,).
        """
        z: np.ndarray = np.random.standard_normal(size=self.p)
        w: np.ndarray = np.linalg.solve(self.L.T, z)

        theta: np.ndarray = self.m + w
        return theta

    def sample(self, size: Tuple[int, ...] = ()) -> np.ndarray:
        """Draw a sample from the Gaussian posterior.

        Args:
            size (Tuple[int, ...], optional): Desired output shape. Defaults to ().

        Returns:
            np.ndarray: Sampled parameter vector of shape (size + (p,)).
        """
        if not size:
            return self._sample_single()

        sample_size = prod(size)

        # z: (sample_size, p)
        # w: (sample_size, p)
        z: np.ndarray = np.random.standard_normal(size=(sample_size, self.p))
        w: np.ndarray = np.linalg.solve(self.L.T, z.T).T

        # m: (1, p)
        # theta: (sample_size, p)
        theta: np.ndarray = self.m[None, :] + w
        return theta.reshape(size + (self.p,))

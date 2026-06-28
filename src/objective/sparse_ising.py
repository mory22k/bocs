from __future__ import annotations

import numpy as np


class RandomSparseIsing:
    """Sparse random Ising objective."""

    def __init__(
        self,
        num_variables: int,
        *,
        density: float = 1.0,
        include_local_field: bool = False,
    ) -> None:
        if num_variables <= 0:
            raise ValueError("num_variables must be positive.")
        if not 0.0 <= density <= 1.0:
            raise ValueError("density must be between 0.0 and 1.0.")

        self.num_variables = num_variables

        mask = np.random.random((num_variables, num_variables)) < density
        J = np.random.standard_normal((num_variables, num_variables)) * mask
        self.J = np.triu(J.astype(float), k=1)

        h = (
            np.random.standard_normal(num_variables)
            if include_local_field
            else np.zeros(num_variables, dtype=float)
        )
        self.h = h.astype(float)

    def energy(self, spins: np.ndarray) -> float | np.ndarray:
        spins = np.asarray(spins, dtype=float)
        is_1d = spins.ndim == 1
        if is_1d:
            spins = spins.reshape(1, -1)
        if spins.ndim != 2:
            raise ValueError("spins must be a 1D or 2D array.")
        if spins.shape[1] != self.num_variables:
            raise ValueError("spins must have shape (..., num_variables).")

        interaction = -np.einsum("ij,bi,bj->b", self.J, spins, spins)
        field = -(spins @ self.h)
        energy = interaction + field
        return float(energy[0]) if is_1d else energy

    def __call__(self, spins: np.ndarray) -> float | np.ndarray:
        return self.energy(spins)

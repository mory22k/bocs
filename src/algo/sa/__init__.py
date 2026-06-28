import numpy as np
from dwave.samplers import SimulatedAnnealingSampler


def _as_square_matrix(matrix: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square 2D array.")
    return matrix


def _sort_samples_by_energy(record: np.recarray) -> np.recarray:
    return np.sort(record, order="energy")


def _qubo_dict_from_matrix(Q: np.ndarray) -> dict[tuple[int, int], float]:
    qubo = {(i, i): float(Q[i, i]) for i in range(Q.shape[0])}
    row, col = np.triu_indices(Q.shape[0], k=1)
    qubo.update(
        {
            (int(i), int(j)): float(Q[i, j])
            for i, j in zip(row, col)
            if Q[i, j] != 0.0
        }
    )
    return qubo


def _ising_couplings_from_matrix(J: np.ndarray) -> dict[tuple[int, int], float]:
    i, j = np.triu_indices(J.shape[0], k=1)
    return {
        (int(row), int(col)): float(J[row, col])
        for row, col in zip(i, j)
        if J[row, col] != 0.0
    }


def sample_ising(
    J: np.ndarray,
    h: np.ndarray | None = None,
    return_multiple: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Sample from an Ising model using D-Wave's Simulated Annealing Sampler.
    The Ising model is defined by the energy function:
        E(x) = - sum_{i < j} J[i, j] * x[i] * x[j] - sum_i h[i] * x[i]
    The D-Wave sampler expects the energy function in the form:
        E(x) = sum_{i < j} J[i, j] * x[i] * x[j] + sum_i h[i] * x[i]
    Therefore, we need to negate J and h when passing them to the sampler.

    Args:
        J: A 2D array representing the coupling strengths between spins. Should be upper-triangular.
        h: A 1D array representing the external magnetic field on each spin.
        return_multiple: Whether to return all reads sorted by energy.
        **kwargs: Additional keyword arguments to pass to the sampler (e.g., num_reads).

    Returns:
        An array containing the sampled spin configuration(s). Each element is either -1 or +1.
    """
    J = _as_square_matrix(J, "J")
    if h is None:
        h = np.zeros(J.shape[0], dtype=float)
    else:
        h = np.asarray(h, dtype=float).reshape(-1)
        if h.shape[0] != J.shape[0]:
            raise ValueError("h must have the same length as J.shape[0].")

    sa_sampler = SimulatedAnnealingSampler()
    response = sa_sampler.sample_ising(
        dict(enumerate(-h)),
        _ising_couplings_from_matrix(-J),
        **kwargs,
    )
    record = _sort_samples_by_energy(response.record)
    if return_multiple:
        return np.asarray(record.sample, dtype=np.int8)
    return np.asarray(record[0].sample, dtype=np.int8)


def sample_qubo(
    Q: np.ndarray,
    return_multiple: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Sample from a QUBO model using D-Wave's Simulated Annealing Sampler.
    The QUBO model is defined by the energy function:
        E(x) = sum_{i <= j} Q[i, j] * x[i] * x[j]
    The D-Wave sampler expects the energy function in the form:
        E(x) = sum_{i <= j} Q[i, j] * x[i] * x[j]
    Therefore, we can directly pass Q to the sampler.

    Args:
        Q: A 2D array representing the QUBO coefficients. Should be upper-triangular.
        return_multiple: Whether to return all reads sorted by energy.
        **kwargs: Additional keyword arguments to pass to the sampler (e.g., num_reads).

    Returns:
        An array containing the sampled binary configuration(s). Each element is either 0 or 1.
    """
    Q = _as_square_matrix(Q, "Q")
    sa_sampler = SimulatedAnnealingSampler()
    response = sa_sampler.sample_qubo(_qubo_dict_from_matrix(Q), **kwargs)
    record = _sort_samples_by_energy(response.record)
    if return_multiple:
        return np.asarray(record.sample, dtype=np.int8)
    return np.asarray(record[0].sample, dtype=np.int8)

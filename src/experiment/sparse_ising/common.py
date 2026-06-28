from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import algo.sa as sa
from objective import RandomSparseIsing


def binary_to_spins(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float) * 2.0 - 1.0


def enumerate_spin_ground_state(
    objective: RandomSparseIsing,
    *,
    num_reads: int = 1000,
    **sa_kwargs: object,
) -> tuple[float, np.ndarray]:
    spins = sa.sample_ising(
        objective.J,
        objective.h,
        return_multiple=True,
        num_reads=num_reads,
        **sa_kwargs,
    )
    energies = np.asarray(objective(spins), dtype=float)
    best_index = int(np.argmin(energies))
    return float(energies[best_index]), np.asarray(spins[best_index], dtype=float)


def sparse_ising_to_binary_coefficients(
    objective: RandomSparseIsing,
) -> np.ndarray:
    """Return exact coefficients for f(x)=objective(2x-1) in BOCS descriptor order."""
    J = objective.J
    h = objective.h
    d = objective.num_variables
    coefficients = np.zeros(1 + d + d * (d - 1) // 2, dtype=float)

    coefficients[0] = -float(np.sum(np.triu(J, k=1))) + float(np.sum(h))
    coefficients[1 : d + 1] = 2.0 * np.sum(J + J.T, axis=1) - 2.0 * h
    iu, ju = np.triu_indices(d, k=1)
    coefficients[d + 1 :] = -4.0 * J[iu, ju]
    return coefficients


def write_sparse_ising_config(
    objective: RandomSparseIsing,
    output_dir: Path,
    *,
    groundstate_energy: float,
    groundstate_spins: np.ndarray,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "config_Jij.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["i", "j", "Jij"])
        for i in range(objective.num_variables):
            for j in range(i + 1, objective.num_variables):
                writer.writerow([i, j, objective.J[i, j]])

    with (output_dir / "config_hi.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["i", "hi"])
        for i in range(objective.num_variables):
            writer.writerow([i, objective.h[i]])

    with (output_dir / "config_groundstate.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "index", "value"])
        writer.writerow(["groundstate_energy", "", groundstate_energy])
        for index, spin in enumerate(np.asarray(groundstate_spins).reshape(-1)):
            writer.writerow(["groundstate_spins", index, spin])

from __future__ import annotations
from collections.abc import Callable
from pathlib import Path
import csv
import numpy as np
from tqdm import tqdm
import time

import algo.sa as sa
from .hlr import HorseshoeGibbsSampler

def variables_to_descriptor(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    is_one_dim = X.ndim == 1
    if is_one_dim:
        X = X.reshape(1, -1)
    n, d = X.shape
    p = 1 + d + d * (d - 1) // 2
    Z = np.ones((n, p), dtype=X.dtype)
    Z[:, 1 : d + 1] = X
    i, j = np.triu_indices(n=d, k=1)
    Z[:, d + 1 :] = X[:, i] * X[:, j]
    if is_one_dim:
        Z = Z.flatten()
    return Z


def coefficients_to_qubo(w: np.ndarray, d: int) -> np.ndarray:
    w = np.asarray(w)
    Q = np.zeros((d, d), dtype=w.dtype)
    iu, ju = np.triu_indices(n=d, k=1)
    Q[iu, ju] = w[d + 1 :]
    i, j = np.diag_indices(d)
    Q[i, j] = w[1 : d + 1]
    return Q


def qubo_to_coefficients(Q: np.ndarray) -> np.ndarray:
    Q = np.asarray(Q)
    d = Q.shape[0]
    p = 1 + d + d * (d - 1) // 2
    w = np.zeros(p, dtype=Q.dtype)
    w[0] = 0.0
    w[1 : d + 1] = np.diag(Q)
    iu, ju = np.triu_indices(n=d, k=1)
    w[d + 1 :] = Q[iu, ju]
    return w


def prepare_initial_dataset(
    objective_function: Callable[[np.ndarray], float],
    *,
    input_dim: int,
    dataset_size: int,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if input_dim <= 0:
        raise ValueError("input_dim must be positive.")
    if dataset_size < 0:
        raise ValueError("dataset_size must be non-negative.")

    dataset_x = np.empty((dataset_size, input_dim), dtype=float)
    energy_parts: list[float] = []

    for index in range(dataset_size):
        x = np.random.randint(0, 2, (input_dim,))
        y = float(objective_function(x))

        dataset_x[index] = x
        energy_parts.append(y)

        if verbose:
            print(f"Sample {index + 1:4d}/{dataset_size:4d} | {y:10.3e}")

    dataset_desc = variables_to_descriptor(dataset_x)
    if not energy_parts:
        dataset_y = np.empty((0,), dtype=float)
    else:
        dataset_y = np.array(energy_parts, dtype=float)
    return dataset_x, dataset_desc, dataset_y


def write_progress_header(output_dir: Path) -> None:
    with (output_dir / "progress.csv").open("w", newline="") as f:
        csv.writer(f).writerow(
            [
                "iteration",
                "next_y",
                "elapsed_time",
                "best_energy",
                "regret",
                "cosine_similarity",
            ]
        )


def append_progress_csv(
    output_dir: Path,
    iteration: int,
    next_y: float,
    elapsed_time: float,
    best_energy: float,
    regret: float | None,
    cosine_similarity: float | None,
) -> None:
    with (output_dir / "progress.csv").open("a", newline="") as f:
        csv.writer(f).writerow(
            [
                iteration,
                next_y,
                elapsed_time,
                best_energy,
                "nan" if regret is None else regret,
                "nan" if cosine_similarity is None else cosine_similarity,
            ]
        )


def run_bocs(
    objective_function: Callable[[np.ndarray], float],
    *,
    # Problem parameters
    input_dim: int,
    dataset_x: np.ndarray,
    dataset_y: np.ndarray,
    num_iter: int,
    # Algorithm parameters
    output_dir: Path,
    # Optional parameters
    ground_truth: np.ndarray | float | None = None,
    true_coefficients: np.ndarray | None = None,
    blr_mcs: int = 200,
    stop_early: bool = False,
    coldstart: bool = False,
    num_reads_per_iter: int = 100,
    tol: float = 1e-6,
) -> None:
    """Run the BOCS algorithm to optimize a black-box objective function.

    Args:
        objective_function (Callable[[np.ndarray], float]): The black-box objective function to be optimized.
            It should take a binary vector as input and return a scalar value.

    Returns:
        np.ndarray: The best solution found by the BOCS algorithm.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    write_progress_header(output_dir)

    # prepare dataset
    dataset_desc = variables_to_descriptor(dataset_x)
    coefficients = np.zeros(dataset_desc.shape[1], dtype=np.float32)
    sigma2 = 1.0
    tau2 = 1.0
    lamb2 = np.ones_like(coefficients, dtype=np.float32)

    print("Starting optimization...")
    progress_bar = tqdm(range(num_iter), desc="SLBO Iteration", disable=False)
    start_time = time.perf_counter()

    for iteration in progress_bar:
        if coldstart:
            coefficients = np.zeros_like(coefficients)
            sigma2 = 1.0
            tau2 = 1.0
            lamb2 = np.ones_like(coefficients)

        sampler = HorseshoeGibbsSampler(
            train_X=dataset_desc,
            train_Y=dataset_y,
            weight=coefficients,
            sigma2=sigma2,
            tau2=tau2,
            lamb2=lamb2,
        )

        coefficients = sampler.sample(num_mcs=blr_mcs, show_progress_bar=False)
        sigma2 = float(sampler.params["sigma2"])
        tau2 = float(sampler.params["tau2"])
        lamb2 = np.asarray(sampler.params["lamb2"], dtype=np.float32)
        Q_estimated = coefficients_to_qubo(coefficients, input_dim)
        next_x = sa.sample_qubo(
            Q_estimated,
            return_multiple=False,
            num_reads=num_reads_per_iter,
        )
        next_y = float(objective_function(next_x))
        next_desc = variables_to_descriptor(next_x.reshape(1, -1))

        dataset_x = np.vstack([dataset_x, next_x.reshape(1, -1)])
        dataset_y = np.append(dataset_y, next_y)
        dataset_desc = np.vstack([dataset_desc, next_desc])

        best_energy = float(np.min(dataset_y))
        regret = best_energy - ground_truth if ground_truth is not None else None
        cosine_similarity = (
            coefficients
            @ true_coefficients
            / (np.linalg.norm(coefficients) * np.linalg.norm(true_coefficients))
            if true_coefficients is not None
            and np.linalg.norm(coefficients) > 0
            and np.linalg.norm(true_coefficients) > 0
            else None
        )
        elapsed_time = time.perf_counter() - start_time

        append_progress_csv(
            output_dir,
            iteration=iteration + 1,
            next_y=next_y,
            elapsed_time=elapsed_time,
            best_energy=best_energy,
            regret=None if regret is None else regret,
            cosine_similarity=None
            if cosine_similarity is None
            else cosine_similarity,
        )

        message = (
            f"Iter {iteration + 1:4d} | "
            f"Next: {next_y:10.3e}, "
            f"Best: {best_energy:10.3e}"
        )
        if cosine_similarity is not None:
            message += f", CosSim: {cosine_similarity:.3f}"
        if regret is not None:
            message += f", Ground: {ground_truth:10.3e}, Regret: {regret:10.3e}"
        progress_bar.write(message)

        if stop_early and regret is not None and regret < tol:
            progress_bar.write(
                f"Regret converged to {regret:.1e} < {tol:.1e}. Stopping optimization."
            )
            break

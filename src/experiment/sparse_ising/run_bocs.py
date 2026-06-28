from __future__ import annotations

import numpy as np

from algo.bocs.bocs import prepare_initial_dataset, run_bocs
from bocs import PROJECT_ROOT
from experiment.common import set_seed, warn_unused_kwargs
from experiment.sparse_ising.common import (
    binary_to_spins,
    enumerate_spin_ground_state,
    sparse_ising_to_binary_coefficients,
    write_sparse_ising_config,
)
from objective import RandomSparseIsing


def run_experiment(
    num_variables: int = 4,
    density: float = 0.5,
    include_local_field: bool = False,
    initial_dataset_size: int = 5,
    seed: int = 0,
    num_iter: int = 10,
    blr_mcs: int = 50,
    stop_early: bool = True,
    coldstart: bool = False,
    num_reads_per_iter: int = 100,
    num_reads_groundstate: int = 1000,
    tol: float = 1e-6,
    **kwargs: object,
) -> None:
    warn_unused_kwargs("sparse_ising.run_bocs.run_experiment", kwargs)
    density = float(density)
    tol = float(tol)
    set_seed(seed)

    spin_objective = RandomSparseIsing(
        num_variables=num_variables,
        density=density,
        include_local_field=include_local_field,
    )

    def objective_function(x: np.ndarray) -> float:
        return float(spin_objective(binary_to_spins(x)))

    groundstate_energy, groundstate_spins = enumerate_spin_ground_state(
        spin_objective,
        num_reads=num_reads_groundstate,
    )
    true_coefficients = sparse_ising_to_binary_coefficients(spin_objective)

    start_type = "coldstart" if coldstart else "warmstart"
    output_dir = (
        PROJECT_ROOT
        / "out"
        / "sparse_ising"
        / (
            f"bocs_n_{num_variables}_init_{initial_dataset_size}_"
            f"d_{density}_h_{int(include_local_field)}_{start_type}"
        )
        / str(seed)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Ground state energy: {groundstate_energy:.4f}")
    write_sparse_ising_config(
        spin_objective,
        output_dir,
        groundstate_energy=groundstate_energy,
        groundstate_spins=groundstate_spins,
    )

    dataset_x, _, dataset_y = prepare_initial_dataset(
        objective_function,
        input_dim=num_variables,
        dataset_size=initial_dataset_size,
    )
    run_bocs(
        objective_function,
        input_dim=num_variables,
        dataset_x=dataset_x,
        dataset_y=dataset_y,
        num_iter=num_iter,
        output_dir=output_dir,
        ground_truth=groundstate_energy,
        true_coefficients=true_coefficients,
        blr_mcs=blr_mcs,
        stop_early=stop_early,
        coldstart=coldstart,
        num_reads_per_iter=num_reads_per_iter,
        tol=tol,
    )

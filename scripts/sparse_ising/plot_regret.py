from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots

from bocs import PROJECT_ROOT

DEFAULT_INPUT_DIR = PROJECT_ROOT / "out" / "sparse_ising"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "sparse_ising" / "regret_n_16.pdf"
NUM_VARIABLES = 16
MAX_ITERATION = 200
PLOT_INTERVAL = 5


def main() -> None:
    progress_files = find_progress_files(DEFAULT_INPUT_DIR, NUM_VARIABLES)
    if not progress_files:
        raise FileNotFoundError(
            f"No progress.csv files found for N={NUM_VARIABLES} under "
            f"{DEFAULT_INPUT_DIR}."
        )

    regret_histories = load_regret_histories(progress_files)
    if not regret_histories:
        raise ValueError(f"No finite regret values found under {DEFAULT_INPUT_DIR}.")

    iterations, means, sems = summarize_regrets(regret_histories, MAX_ITERATION)
    plot_regret(
        iterations[PLOT_INTERVAL - 1 :: PLOT_INTERVAL],
        means[PLOT_INTERVAL - 1 :: PLOT_INTERVAL],
        sems[PLOT_INTERVAL - 1 :: PLOT_INTERVAL],
        num_variables=NUM_VARIABLES,
        num_runs=len(progress_files),
        output_path=DEFAULT_OUTPUT,
    )
    print(f"Wrote {DEFAULT_OUTPUT}")


def find_progress_files(input_dir: Path, num_variables: int) -> list[Path]:
    pattern = f"bocs_n_{num_variables}_*/[0-9]*/progress.csv"
    return sorted(input_dir.glob(pattern))


def load_regret_histories(progress_files: list[Path]) -> list[dict[int, float]]:
    regret_histories: list[dict[int, float]] = []

    for progress_file in progress_files:
        regret_history: dict[int, float] = {}
        with progress_file.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                iteration = int(row["iteration"])
                regret = float(row["regret"])
                if np.isfinite(regret):
                    regret_history[iteration] = regret
        if regret_history:
            regret_histories.append(regret_history)

    return regret_histories


def summarize_regrets(
    regret_histories: list[dict[int, float]],
    max_iteration: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_iteration < 1:
        raise ValueError("MAX_ITERATION must be positive.")

    iterations = np.arange(1, max_iteration + 1)
    regret_matrix = np.vstack(
        [
            pad_regrets(regret_history, max_iteration)
            for regret_history in regret_histories
        ]
    )
    means = regret_matrix.mean(axis=0)
    sems = (
        regret_matrix.std(axis=0, ddof=1) / np.sqrt(regret_matrix.shape[0])
        if regret_matrix.shape[0] > 1
        else np.zeros(max_iteration, dtype=float)
    )

    return iterations, means, sems


def pad_regrets(regret_history: dict[int, float], max_iteration: int) -> np.ndarray:
    first_iteration = min(regret_history)
    last_regret = regret_history[first_iteration]
    padded = np.empty(max_iteration, dtype=float)

    for iteration in range(1, max_iteration + 1):
        if iteration in regret_history:
            last_regret = regret_history[iteration]
        padded[iteration - 1] = last_regret

    return padded


def plot_regret(
    iterations: np.ndarray,
    means: np.ndarray,
    sems: np.ndarray,
    *,
    num_variables: int,
    num_runs: int,
    output_path: Path,
) -> None:
    scienceplots.plt.style.use(["science", "scatter"])
    fig, ax = plt.subplots()
    ax.errorbar(
        iterations,
        means,
        yerr=sems,
        marker="o",
        capsize=1.0,
        markerfacecolor="none",
        label=rf"$N={num_variables}$ ({num_runs} runs)",
    )
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Regret")
    ax.set_yscale("log")
    ax.set_ylim(1e-3)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

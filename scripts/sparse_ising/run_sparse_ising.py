from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import cast

from bocs import PROJECT_ROOT
from experiment.common.config_jobs import build_jobs, print_job_list
from experiment.sparse_ising.run_bocs import run_experiment as run_bocs_experiment

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sparse_ising.toml"


def main() -> None:
    args = parse_args(
        DEFAULT_CONFIG,
        description="Run sparse Ising BOCS jobs from a TOML config.",
    )
    jobs = build_jobs(args.config)

    run_jobs = args.run_all or (args.wet_run and args.index is not None)
    if not run_jobs:
        print_job_list(jobs)
        return

    if args.run_all:
        for index, job in enumerate(jobs):
            run_job(index, len(jobs), job)
        return

    index = args.index
    if index is None:
        raise ValueError("--wet-run requires --index unless --run-all is set.")
    run_job(index, len(jobs), jobs[index])


def parse_args(default_config: Path, *, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument(
        "--wet-run",
        action="store_true",
        help="Run the selected job. Requires --index.",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run all jobs in the config file. Overrides --index and --wet-run.",
    )
    return parser.parse_args()


def run_job(index: int, num_jobs: int, job: dict[str, object]) -> None:
    if index < 0 or index >= num_jobs:
        raise IndexError(f"Job index {index} is out of range for {num_jobs} jobs.")

    method = job["method"]
    if method != "bocs":
        raise ValueError(f"Only BOCS is implemented, got method: {method}")

    kwargs = job["params"]
    if not isinstance(kwargs, dict):
        raise TypeError("job params must be a dict.")
    kwargs = cast("dict[str, object]", kwargs)

    print(f"Selected job {index}/{num_jobs}: {method}")
    print(kwargs)
    experiment = cast("Callable[..., None]", run_bocs_experiment)
    experiment(**kwargs)


if __name__ == "__main__":
    main()

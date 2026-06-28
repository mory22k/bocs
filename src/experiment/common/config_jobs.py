from __future__ import annotations

import itertools
import tomllib
from pathlib import Path


def build_jobs(config_path: Path) -> list[dict[str, object]]:
    with config_path.open("rb") as f:
        config = tomllib.load(f)

    jobs: list[dict[str, object]] = []
    defaults = config.get("defaults", {})
    default_grid = config.get("grid", {})

    for job_config in config["jobs"]:
        method = job_config["method"].strip().lower()
        fixed_params = defaults | job_config.get("params", {})
        grid = default_grid | job_config.get("grid", {})

        if grid:
            grid_keys = list(grid)
            grid_values = [grid[key] for key in grid_keys]
            grid_params_list = [
                dict(zip(grid_keys, values, strict=True))
                for values in itertools.product(*grid_values)
            ]
        else:
            grid_params_list = [{}]

        for grid_params in grid_params_list:
            params = fixed_params | grid_params
            params = {key: value for key, value in params.items() if value is not None}
            jobs.append({"method": method, "params": params})

    return jobs


def print_job_list(jobs: list[dict[str, object]]) -> None:
    print(f"Total jobs: {len(jobs)}")
    for index, job in enumerate(jobs):
        print(f"[{index}] {job['method']}: {job['params']}")

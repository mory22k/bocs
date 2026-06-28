# bocs

Experimental code for searching ground states of sparse Ising models with
BOCS (Bayesian Optimization of Combinatorial Structures).

## Setup

Install the Python and uv toolchain declared in `mise.toml`:

```bash
mise install
```

Use uv to create the environment and install development dependencies:

```bash
uv sync --all-groups
```

When running Python directly in this repository, use the Python executable
inside `.venv`.

```bash
.venv/bin/python --version
```

## Running Sparse Ising Experiments

The experiment generates a sparse random Ising model and searches for its
minimum energy with BOCS. Experiment settings are managed with TOML files.

- Standard configuration: `configs/sparse_ising.toml`
- Small smoke-test configuration: `configs/sparse_ising_test.toml`

### 1. List Jobs

Run the script without execution flags to print the jobs expanded from the
configuration file. This does not run any experiments.

```bash
.venv/bin/python scripts/sparse_ising/run_sparse_ising.py
```

To specify a configuration file:

```bash
.venv/bin/python scripts/sparse_ising/run_sparse_ising.py \
  --config configs/sparse_ising_test.toml
```

### 2. Run a Single Job

Specify an index from the job list and add `--wet-run` to run that job.

```bash
.venv/bin/python scripts/sparse_ising/run_sparse_ising.py \
  --config configs/sparse_ising_test.toml \
  --index 0 \
  --wet-run
```

To run job 0 from the standard configuration:

```bash
.venv/bin/python scripts/sparse_ising/run_sparse_ising.py \
  --index 0 \
  --wet-run
```

### 3. Run All Jobs

Run all jobs expanded from the configuration file in order.

```bash
.venv/bin/python scripts/sparse_ising/run_sparse_ising.py --run-all
```

To run all jobs from another configuration file:

```bash
.venv/bin/python scripts/sparse_ising/run_sparse_ising.py \
  --config configs/sparse_ising_test.toml \
  --run-all
```

## Configuration Files

Configuration files are organized with `[defaults]`, `[grid]`, and `[[jobs]]`.

```toml
[defaults]
num_variables = 16
density = 0.5
include_local_field = true
initial_dataset_size = 5
num_iter = 200
blr_mcs = 50
stop_early = true
num_reads_per_iter = 100
num_reads_groundstate = 1000
tol = 1e-6

[grid]
seed = [0, 1, 2, 3, 4]
coldstart = [false]

[[jobs]]
method = "bocs"
```

Main parameters:

- `num_variables`: Number of Ising variables
- `density`: Nonzero density of the interaction matrix
- `include_local_field`: Whether to include local fields
- `initial_dataset_size`: Number of random evaluations before BOCS starts
- `num_iter`: Maximum number of BOCS iterations
- `blr_mcs`: Number of samples for Bayesian linear regression
- `stop_early`: Whether to stop when regret becomes smaller than `tol`
- `num_reads_per_iter`: Number of reads for solving the QUBO at each iteration
- `num_reads_groundstate`: Number of reads for estimating the ground state used in regret calculation
- `tol`: Early-stopping threshold
- `seed`: Random seed
- `coldstart`: Whether to reinitialize regression parameters at each iteration

Values written as arrays under `[grid]` are expanded as a Cartesian product.
For example, specifying five `seed` values creates five jobs from the same
`[[jobs]]` entry. You can also add `params` or `grid` under each `[[jobs]]`
entry to override `[defaults]` or the top-level `[grid]`.

## Outputs

Experiment results are saved under `out/sparse_ising/`. The output directory
name includes the problem size, initial dataset size, density, local-field flag,
and warmstart/coldstart mode, followed by a directory for the seed.

Example:

```text
out/sparse_ising/bocs_n_16_init_5_d_0.5_h_1_warmstart/0/
```

Each run directory contains the following CSV files:

- `progress.csv`: Objective value, elapsed time, best energy, regret, and coefficient cosine similarity for each iteration
- `config_Jij.csv`: Interaction coefficients of the generated Ising model
- `config_hi.csv`: Local fields of the generated Ising model
- `config_groundstate.csv`: Ground-state energy and spins used for regret calculation

## Regret Plot

Aggregate the `N=16` experiment results under `out/sparse_ising/` and save the
mean regret with standard error as a PDF.

```bash
.venv/bin/python scripts/sparse_ising/plot_regret.py
```

Output path:

```text
reports/sparse_ising/regret_n_16.pdf
```

The current plotting script uses fixed values for

- `NUM_VARIABLES = 16`
- `MAX_ITERATION = 200`
- `PLOT_INTERVAL = 5`

To aggregate another problem
size or iteration count, edit the constants in
`scripts/sparse_ising/plot_regret.py`.

## Development

Run local verification:

```bash
uv run ruff check .
uv run ty check
```

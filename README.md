## Development

Install the Python, uv, and Rust toolchain declared in `mise.toml`:

```bash
mise install
```

Use uv to create the environment and install development dependencies:

```bash
uv sync --all-groups
```

Build the Rust extension in editable mode during development:

```bash
uv run maturin develop
```

Run local verification:

```bash
uv run ruff check .
uv run ty check
uv run python -c "import bocs._bocs as rust; print(rust.hello_from_rust())"
```

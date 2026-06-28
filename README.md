## Development

Install the Python and uv toolchain declared in `mise.toml`:

```bash
mise install
```

Use uv to create the environment and install development dependencies:

```bash
uv sync --all-groups
```

Run local verification:

```bash
uv run ruff check .
uv run ty check
```

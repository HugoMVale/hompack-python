# Repository instructions

## Project structure

- `src/hompack/` contains the Python package and its public API.
- `tests/` contains the Python test suite.
- Each solution method has its own module (e.g. `_normal_flow.py`) and is registered in
  `_METHODS` and `Method` in `_solve.py`. Public result types are common to all methods.
- Dense and sparse Jacobians are not separate methods: each method has a HOMPACK solver for
  both (e.g. `nf` and `ns`), and `jac_sparsity` selects which one is used.
- SciPy is not a runtime dependency. Do not import it in `src/`; sparse matrices are
  recognized by their interface (see `_sparse.py`).
- New Python modules must be listed in `python.install_sources` in `meson.build`.
- `meson.build` builds and packages the native HOMPACK shared library.
- `subprojects/hompack/` is pulled from another repository and must not be edited here. The upstream repository is the source of truth for the Fortran implementation; make native-source changes there.
- `docs/` contains the MkDocs documentation.

## Development setup and checks

Use Python 3.12 or newer, `uv`, and a Fortran compiler supported by Meson. From the repository root:

```sh
uv sync
uv pip install -ve . --no-build-isolation
uv run --frozen pytest
uv run pre-commit install --hook-type pre-push
```

The pre-push hook runs Ruff linting, Ruff format checks, and Pyrefly type
checking before pushing to a remote.

The editable install compiles the native library, so it must be rerun after changes that affect the native build or packaged library. To build the documentation, install the docs group and run `uv run mkdocs build`.

## Code conventions

- Keep Python source under `src/hompack/`; use the existing Ruff configuration in `pyproject.toml`.
- All public methods require full docstrings in NumPy style.
- Test functions require a docstring; a simple one-line docstring is sufficient.
- Add or update focused tests in `tests/` for behavior changes.
- Keep packaging and native build changes consistent with the root `meson.build` and `pyproject.toml`.
- Do not edit generated build artifacts or downloaded/vendor-managed subproject files. In particular, never modify `subprojects/hompack/` in this repository.

# Repository Guidelines

## Project Structure & Modules
- Core C++ sources live in `src/` with paired headers (`*.hpp`) and implementations (`*.cpp`). Adaptive mesh, HPS algorithm, MPI, and patch logic are organized by class (e.g., `FiniteVolume*`, `Mesh`, `Quadtree`).
- Tests are in `test/` (`test_*.cpp`, GoogleTest) with an `mpi/` subfolder reserved for parallel cases.
- User-facing examples are in `examples/` (see example README and generated VTK output). Reference docs and papers sit in `docs/`, `paper.md`, and `paper.bib`.
- External dependencies and vendored third-party code live in `extern/` (includes GoogleTest); large build artifacts are kept out of source but multiple `build-*` folders may be present—prefer creating a fresh `build/`.

## Build, Test, and Development
- Configure with CMake; use MPI compilers explicitly:
  - `cmake -S . -B build -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc -DMPI_PATH=/path/to/mpi`
  - Add `-DFISHPACK90_PATH=... -DP4EST_PATH=... -DPETSC_PATH=...` if preinstalled; set `-DWITH_MATPLOTLIBCPP=true` plus Python vars for plotting.
- Build: `cmake --build build --parallel` (generates `EllipticForest` and example binaries).
- Tests: `ctest --test-dir build` or `cmake --build build --target test`. Ensure GoogleTest discovers new cases via `test/CMakeLists.txt`.
- Installation: `cmake --install build` if packaging.

## Coding Style & Naming
- C++17 code with 4-space indentation; prefer brace-on-newline matching existing files.
- Types use PascalCase (`EllipticForestApp`), member variables often end with `_`, functions/methods use camelCase, and free/static helpers lean snake_case when already established.
- Keep headers self-contained and include order consistent with local patterns (`"Header.hpp"` then `<system>`).
- No repo-wide formatter is enforced; mirror nearby style and keep templates/generics readable.

## Testing Guidelines
- Add unit tests in `test/test_<area>.cpp`; name fixtures and tests after the class/function under test.
- Use GoogleTest assertions; for MPI-sensitive logic, isolate into `test/mpi/` and guard with runtime checks before enabling in CTest.
- Keep tests deterministic; prefer small grids and light problem sizes to keep CI fast.

## Commit & Pull Request Practices
- Workflow follows GitFlow: branch from `develop`, merge to `develop`, and keep `main` stable.
- Commit messages in history are concise, sentence-style summaries (present tense preferred). Group related edits into one commit.
- PRs should describe the change, list build/test commands run, and link issues. Include screenshots or VTK output references when visuals change.
- Ensure CI passes and that new public APIs are covered by tests or examples.

# CPU contest runner

The standard Linux API wheel build packages this executable alongside
the static IOPDDL solver and the Python bounds extension. Users install one wheel for both contest
experiments. There is no separate contest package.

The compiler and offline JAX APIs use the request formulation. Contest
graphs come as JSON with explicit node lifetimes, aliases and edge costs.
The CPU target restores the problem formulation from the same
[auto-sharding revision](../modern_jax/versions.env) and links the
[package’s OR-Tools 9.12 dependency](../modern_jax/overlays/jax/MODULE.bazel).
It does not register a new optimizer backend or change the JAX solver.

* `contest.patch` sets eight workers, validates the requested seed and
  calls a local observer. The experiments select the native memory reducer.
* `contest_observer.h` calls `SatSolveProto` with an incumbent callback,
  as the request runner does. The observer maps variables directly to node
  strategies and flushes each vector and its monotonic elapsed time. It
  requires no change to the OR-Tools SAT interface. The JAX module's
  protobuf text-format patch is shared by the build.
* `contest_driver.cc` checks the linked OR-Tools version and reads one JSON
  problem. The driver accepts integral budgets from 1 to 600 seconds. A
  successful process can report that no feasible solution was returned.

## Build and smoke test

Use CPython 3.12, GNU C++ with static OpenMP and libc, CMake, Git, patch,
curl, Bazel 7.4.1 and the usual JAX build prerequisites on Linux x86-64.
Run from the repository root. The build downloads pinned sources.

```bash
export BAZEL_PATH=/absolute/path/to/bazel
python -m pip wheel --no-deps . -w dist
python -m pip install --no-deps dist/jax_iopddl-*.whl
python tests/test_contest.py
python tests/test_bounds.py
python tests/test_penalty_cli.py "$(command -v iopddl)"
```

For a cluster build, preparation and compilation can run on different
nodes with a shared filesystem. Run `bash integrations/contest/prepare.sh
/path/to/new-directory`, then `bash integrations/contest/build.sh
/path/to/new-directory "$BAZEL_PATH"`. Set `IOPDDL_CONTEST_BINARY` to the
absolute path of the resulting `jax-iopddl-contest` when building the wheel.
`IOPDDL_STATIC_BINARY` can point to the verified static `iopddl`
with `-w global` support. For older glibc toolchains that fail to start a
static PIE, build this executable with `-DIOPDDL_STATIC_SOLVER=ON
-DIOPDDL_STATIC_PIE=OFF` and run the CTest suite before packaging. These inputs affect only
the build. The wheel contains both executables.

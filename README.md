# JAX IOPDDL

Patched JAX and OpenXLA wheels with the IOPDDL automatic sharding solver.
[Download the preview bundles](https://github.com/ti2-group/jax-iopddl/releases/tag/v0.1.0-rc.11).

## CPU contest experiments

The Linux x86-64 API wheel (0.1.0rc11) contains the static `iopddl`
solver, the OR-Tools 9.12 `jax-iopddl-contest` executable and the
`_toulbar` lower-bound extension. In a clean CPython 3.12 environment
you can run the CPU tools without installing JAX or CUDA.

```bash
python -m pip install --no-deps /path/to/jax_iopddl-0.1.0rc11-cp312-cp312-manylinux_2_28_x86_64.whl
jax-iopddl-contest --version
python -c 'import _toulbar; print(_toulbar.__file__)'
iopddl example.json 5 -m node
iopddl example.json 5 -w global
iopddl example.json 5 -m bundle
```

The adaptive node solver is still the default. `-w nodes` selects it
explicitly. [The historical global ablation](https://github.com/ti2-group/iopddl_experiments/blob/3a300c7ef59805120f056258e374d2bb60d6c279/solver/main.cpp#L1856-L1920)
shares the randomized first sweep, then assigns one common weight to
all nodes in each trial. The current solver retains its incumbent validation
and timing behavior. The global tuner and `-m bundle` are mutually exclusive.

For greedy ablation data, add `--trace-greedy` to the command. The solver
prints one `# Solver time:` record for each completed feasible refinement,
including the time in the inner solve, time in greedy refinement, integer
cost before and after the pass, round number and elapsed wall time at the
end of the pass. All times are in seconds. Background greedy search and
exact solves have no such pass. The flag is off by default.

The [bounds extension](bounds/toulbar.cpp) uses the bundled Toulbar2
sources with separate compile flags for dual callbacks. It exposes the
same `_toulbar.solve` interface as the standalone `iopddl-toulbar`
distribution. Install only one provider per environment. The independent
CP-SAT lower-bound scripts also require the Python `ortools` package.

The [contest build](integrations/contest/README.md) adds an independent
JSON entry point for the original XLA problem formulation. The optimizer
and staged JAX APIs keep using the request runner in the matching jaxlib
wheel. The CUDA bundle instructions below still apply to those APIs.
Earlier preview wheels remain unchanged.

## Install on Linux x86-64

Use CPython 3.12 and an NVIDIA driver compatible with your CUDA version.
The wheel contains a statically linked CPU solver. It runs without a system C++ or OpenMP runtime. JAX and the CUDA libraries still use the host driver and system libraries.

| Bundle | Compiled targets |
| --- | --- |
| CUDA 12 | P100 (6.0), V100 (7.0), A100 (8.0), RTX A6000 (8.6) |
| CUDA 13 | A100 (8.0), RTX A6000 (8.6) |

Select one bundle in a fresh directory. CUDA 12 pins cuBLAS 12.8, cuDNN 9.8 and NCCL 2.21.5 for Pascal and Volta. Keep the bundled requirements file in the install command.
Hardware support for individual kernels and data types varies.

```bash
set -e
cuda=12  # or 13
base=https://github.com/ti2-group/jax-iopddl/releases/download/v0.1.0-rc.11
bundle=jax-iopddl-cuda${cuda}-cp312-linux-x86_64
curl -fLSs "$base/$bundle.tar.gz" -o "$bundle.tar.gz"
curl -fLSs "$base/SHA256SUMS" -o SHA256SUMS
grep -F "  $bundle.tar.gz" SHA256SUMS | sha256sum -c -
tar -xzf "$bundle.tar.gz"
cd "$bundle"
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ./*.whl -r requirements.txt
python -c 'import jax; print(jax.devices("gpu"))'
```

### Install the API wheel from PyPI

For versions published on PyPI, download and verify the matching CUDA bundle
as above. From the extracted directory, pass the four patched JAX wheels to
pip and request the matching PyPI package version. Set `version` to the
package version for that release, such as `0.1.0rc11` for `v0.1.0-rc.11`.

```bash
python -m pip install "jax-iopddl==$version" ./jax-*.whl ./jaxlib-*.whl \
  ./jax_cuda*-*.whl -r requirements.txt
```

## Ara cluster

Use the CUDA 12 bundle with V100 and P100 GPUs. On Ara, load
`module load intel/python/2025.0.0` before the installation above and use
`python -m venv .venv` if needed. Run the GPU check inside a Slurm allocation.
For example, from the extracted directory with an installed environment

```bash
srun -p s_mgx1 --gres=gpu:v100:2 -c 6 --mem=24G -t 00:15:00 \
  .venv/bin/python -c 'import jax_iopddl as io; print(io.Optimizer(mesh=(2,)).cost_model)'
```

Leave `CUDA_VISIBLE_DEVICES` under Slurm control. Ara's V100 driver 550.54.14
failed to initialize a two-GPU communicator with NCCL 2.32.7. The CUDA 12
bundle uses the version that passed the collective and optimizer checks.

On P100 and V100 devices with driver 550.54.14, the optimizer and calibration
default `NCCL_CUMEM_ENABLE` and `NCCL_CUMEM_HOST_ENABLE` to `0` for the
process. Call the optimizer before the first NCCL collective. For these
devices the optimizer disables XLA command buffers for its compilations
because the driver rejected a CUDA graph memset during Gemma inference.
Explicit NCCL environment variables and the corresponding XLA flag take
precedence. On these systems with eight or more GPUs, calibration defaults
to two dependent collectives per timing sample, preserving all 20 timing
iterations. Larger batches can exhaust NCCL allocations. Other GPUs and
drivers keep their existing settings.

On 16 GiB cards, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before starting
Python so the calibration and compilation subprocesses have free GPU memory.

## Automatic sharding

The fifth wheel installs the Python optimizer and solver executable together.
Use at least two local NVIDIA GPUs and the matching patched JAX wheels.

```python
import numpy as np
import jax_iopddl as io

optimizer = io.Optimizer(mesh=(2,), cost_model="auto", refine="auto")

@optimizer.jit
def project(x, w):
    return (x @ w) @ w

x = np.ones((256, 1024), np.float32)
w = np.full((1024, 1024), 0.5, np.float32)
y = project(x, w)
print(project.plan.summary())
print(project.plan.benchmark(x, w).summary())
```

For eight GPUs use `mesh=(2, 4)`. Devices follow local JAX order. The API
creates automatic mesh axes. Without a named input layout the smallest input
is replicated to carry the mesh. Use `optimizer.jax_mesh` for explicit layouts.
For large models, compile from `jax.ShapeDtypeStruct` inputs, then load weights
according to `plan.input_shardings`. Host callbacks are unsupported.

```python
model = io.calibrate(mesh=(2,), dtypes=("float32",))
model.save("profile.json")
optimizer = io.Optimizer(mesh=(2,), cost_model=io.CostModel.load("profile.json"),
                         memory_budget=io.GiB(40), timeout=60)
plan = optimizer.compile(lambda x, w: (x @ w) @ w, x, w)
print(plan.solver, plan.coverage)
y = plan(x, w)
```

Automatic mode calibrates on first use. Run with idle GPUs. It measures
GEMMs, memory bandwidth, device launch intervals and collectives across
mesh axes. Explicit calibration refreshes the baseline. Automatic lookup
reuses compatible profiles including refinements in
`~/.cache/jax-iopddl` (override with `cache_dir` or `JAX_IOPDDL_CACHE_DIR`).
A mesh, device order, topology, driver or CUDA package mismatch rejects
an explicit snapshot and gives automatic mode a separate cache entry.

* `refine="warn"` (default) reports coverage gaps without profiling more kernels.
* `"auto"` measures missing or noisy supported GEMM shapes from optimized HLO
  and recompiles once. New layouts can still have gaps.
* `"always"` remeasures every supported GEMM in that graph once.
* `"never"` skips refinement and coverage warnings.

Refinement does not fit end-to-end runtimes. Collective gaps are reported only.
Use `fused_int8=True` for the supported row-scaled INT8 dequantization pattern.
Use `solver="cp_sat"` for XLA's native CP-SAT backend. It uses the runner
included in the matching `jaxlib` wheel, with eight workers and the
optimizer's seed and wall-clock timeout. For calibrated INT8 prices
with CP-SAT, load those prices in the `CostModel`.

The current source uses the [reference IOPDDL node solver](https://github.com/ti2-group/iopddl_experiments/tree/c069b7180dd5f48bfeffa002fad865eec86bb115/solver)
with validated compiler incumbents and atomic JSON output. Memory constraints
count live node buffers. Edges retain time costs and compatibility constraints.
The optimizer disables temporary resharding memory on older compiler plugins too.
The native CP-SAT model follows XLA’s request builder from [OpenXLA 1975d22](https://github.com/openxla/xla/tree/1975d22b488a0c4c68f4c65463a5f12591d79505/xla/hlo/experimental/auto_sharding).
We check the parameter setter and solver status before reading any solution.
The [OR-Tools 9.12 patch](https://github.com/ti2-group/jax-iopddl/blob/main/integrations/modern_jax/overlays/jax/third_party/ortools_parameter_text.patch)
uses protobuf text format for the parameter round trip. Run
`python tests/check_builtin_cpsat.py` on two GPUs to compare the built-in
solver against exhaustive enumeration on a six-node graph.
For direct XLA calls with eight workers and a wall-clock budget, set
`XLA_AUTO_SHARDING_CPSAT_WORKERS=8` and `XLA_AUTO_SHARDING_CPSAT_WALL_TIME=1`
alongside `XLA_AUTO_SHARDING_TIMEOUT_SECONDS` before importing JAX. Without
overrides the built-in backend retains 32 workers and deterministic time.
These source changes do not modify previously published preview archives.

Each compile runs the compiler in a separate process to isolate calibration
tables. The timeout applies to each solver call. Compilation time includes
the solver and any refinement pass, excluding initial hardware calibration.
The objective is a predicted duration in nanoseconds. Solver elapsed time
and first publication of the best incumbent are in seconds when available.
Memory values are bytes per GPU. Compiled memory comes from XLA buffer
assignment and excludes allocator overhead. The budget defaults to 95% of
the smallest JAX device limit. A compiled plan above budget raises MemoryError.
Benchmark samples are synchronized seconds excluding argument placement,
with a warning for absolute prediction error above 25% of the median.

## Releases

Set the version in `pyproject.toml`, then tag the release commit with the
matching `v` tag and push the tag. For example, use `v0.1.0-rc.11` for
`0.1.0rc11`. The workflow builds and tests both CUDA bundles, publishes them
to GitHub Releases, then publishes the tested API and solver wheel to PyPI.

Before the first PyPI release, configure a [Trusted Publisher](https://pypi.org/manage/account/publishing/)
for `jax-iopddl` with owner `ti2-group`, repository `jax-iopddl`, workflow
`release.yml` and environment `pypi`.

The native targets run independently. Each uses a persistent Bazel disk
cache scoped by CUDA major version, wheel and toolchain. Changes to the
pinned sources or build scripts create a new key. The previous compatible
cache supplies candidates and Bazel checks individual action inputs.
A five-hour checkpoint transfers unfinished builds to a fresh runner using
a temporary artifact. Both complete wheel sets are tested on CPU.

## Rematerialization and optional crosscuts

The source build fixes double subtraction of dead outputs during XLA
rematerialization. The solver still needs an independent compiled-memory check.
Enable crosscuts directly when constructing an optimizer or with replace.

```python
optimizer = io.Optimizer(mesh=(2,), crosscuts="exact")
plan = optimizer.compile(fn, *args)
print(plan.crosscut_count)
relaxed = optimizer.replace(crosscuts="relaxed")
```

* `False` (default) leaves layers untied.
* `"exact"` or `True` matches repeated roles, ordered layouts and price tables.
* `"relaxed"` permits different prices and preserves each occurrence's costs.
* `"combined"` also allows matching across even and odd layers.

All modes keep the original lifetimes and constrain only matched choices.
The optimizer discovers links on the current graph with either external
solver. No separate export or environment configuration is needed.
A count of zero means no qualifying repetitions were found. See the
[model and upstream inventory](https://github.com/ti2-group/jax-iopddl/blob/main/docs/UPSTREAM.md) for recognized layer names,
the direct XLA file interface and the built-in CP-SAT path.

### Separate graph export, CPU solving, and GPU replay

Use the usual `Optimizer.compile` for one-call sharding on a GPU. Its returned
`Plan.assignment` contains the complete graph-bound strategy vector. For an
offline pipeline, save the calibration once on CUDA. New calibrations include
the XLA CUDA target, allocator limit, mesh and device order.

```python
import jax_iopddl as io

# Calibration on the intended GPU placement:
io.calibrate((2, 4)).save("v100-2x4.json")

# Export can run on a CPU host with the CUDA compiler wheel installed:
optimizer = io.Optimizer(cost_model=io.CostModel.load("v100-2x4.json"))
problem = optimizer.export(step, *abstract_inputs)
problem.save("gemma-8gpu")

# The matching jaxlib wheel contains the host-only request runner:
result = io.ShardingProblem.load("gemma-8gpu").solve(
    solver="cp_sat", seed=1, workers=8, timeout=3600,
    checkpoints=(300, 1800, 3600),
)
result.save("seed-1.json")

# Replay on the same placement:
checkpoint = result.checkpoints[3600]
if checkpoint is not None:
    plan = optimizer.replay(step, *abstract_inputs, assignment=checkpoint.assignment)
```

For offline export with XLA's default prices, use
`Optimizer(target=cuda_target, cost_model=None)`. Capture a live target with
`CudaTarget.from_visible_devices(mesh)`. With visible CUDA devices and no
explicit mesh, `Optimizer()` uses a one-dimensional mesh over the local devices.
For an older saved calibration, use `model.with_target(cuda_target)` to add
the target while retaining its measurements.

The native request runner uses the built-in XLA request formulation.
Checkpoints select the lowest exact graph objective of the feasible
incumbents published by each cutoff. The distinct solver return is
`result.returned`. Replay verifies the compiler's reconstructed graph before
using an assignment. Both `Optimizer(solver="cp_sat").compile(...)` and
`ShardingProblem.solve(solver="cp_sat")` use the same native solver path.

### Solver objective reporting

`Assignment.objective` and `SolverResult.objective` contain the raw integer
score returned by the solver. XLA exports `objective_offset` alongside the
graph and records it in each assignment. The offset is the sum of the
integer-truncated constants added to communication costs so the solver can
use nonnegative edge tables. These constants apply equally to every feasible
assignment of a given graph.

Use `reported_objective` to compare scores after subtracting that constant.
`Plan.summary()` and `Plan.predicted_time` use the same reported score. The
raw objective remains available for checkpoint and replay validation.
A missing offset in an older export is represented by `None` and the
reported value then uses the raw score. Measured execution time comes from
benchmark samples or replay timings. Reporting does not apply any
post-compilation corrections to the objective.

### Optional layout pricing for Volta

The layout-cost branch adds optional settings for calibrated models.
Enable each switch independently with 1 in the model’s `compiler_prices`. Keep the
same compiler build and model for export and replay. Changing either can
change graph hashes and requires a fresh export. Never edit a stored digest
to force replay.

| Setting | Effect |
|---|---|
| `XLA_AUTO_SHARDING_PRICE_RESHAPE_CHAINS` | On a multi-axis Shardy mesh, price the materialized replicated form of eligible single-use dimension-only reshapes feeding a replicated dot operand. This models the gather order after the no-op reshard folds. |
| `XLA_AUTO_SHARDING_PRICE_PARTIAL_ROUTES` | When a direct reshard is unavailable, recognize divisible two-stage changes in partial replication. Price the intermediate gather, exchange and final permutation on their actual participants. Unsupported patterns retain the existing fallback. |
| `XLA_AUTO_SHARDING_SPLIT_KN_RHS_NS_PER_BYTE` | Empirical cost per local BF16 right-hand matrix byte when the contracting and output dimensions are both tiled. Set this positive coefficient only with applicable hardware measurements. Omission leaves the base calculation unchanged. |
| `XLA_AUTO_SHARDING_SHARED_K_FLAT_NS_PER_BYTE` and `XLA_AUTO_SHARDING_SHARED_K_HOST_NS_PER_BYTE` | Optional pairwise cost for a contracting projection and a narrower projection sharing a rank-three activation on a 2D mesh. The second projection must tile only non-contracting dimensions and replicate its weight. The first must split its weight only on K. Prices use nanoseconds per gathered output byte on the full mesh or physical axis zero respectively. Both default to zero. |
| `XLA_AUTO_SHARDING_MIXED_K_HOST_NS_PER_BYTE` and `XLA_AUTO_SHARDING_MIXED_K_REPLICATED_NS_PER_BYTE` | Optional additional cost when a shared activation can cause a BF16 matrix split across both K and N to lose its host K split during propagation. The first rate applies if the activation producer uses the host axis on a non-contracting dimension, the second if replicated. Set in ns per gathered byte of the local N slice, net of the existing split K/N term. Assumes a two-dimensional host-by-local mesh and a rank-three activation shared with a narrower projection. Both default to zero. |
| `XLA_AUTO_SHARDING_PIN_CONTRACTION_INPUTS` | Experimental execution setting. Preserve selected dot input layouts on all-reduce strategies through the HLO-to-Shardy handoff using explicit sharding constraints. This can change generated collectives, memory use, numerical reductions and runtime. It is independent of the graph pricing options. |
| `XLA_AUTO_SHARDING_PRESERVE_SHARED_K` | Execution-only option for unbatched all-reduce dots with a rank-three activation, a matrix weight and matching K partitions. Preserve both selected operand layouts with use-specific Shardy constraints when multiple dots share the activation or require different layouts of a shared weight. This covers forward and backward vocabulary projections. The flag defaults to zero. Set to 1 in the profile's compiler prices for offline compilation and replay. The graph, strategy indices and prices stay fixed. Kernel tuning, compiled memory and floating-point reduction order can change. |

The matrix price addresses unmodeled work after propagation. It is an
estimate for a class of layouts. It does not change the execution path,
the reported memory footprint or feasibility checks. Run
`python tests/check_split_kn.py /path/to/inference-8.json` to verify its
scope on an offline target.

The reshape option preserves the one-dimensional strategies and original
node indices. It forbids inconsistent pairs using the existing edge
constraints. It skips externally annotated, aliased or shared reshapes,
all-reduce inputs and reshapes without a feasible replicated option.
With a calibrated 2 × 4 V100 model, run
`python tests/check_reshape_chain.py /path/to/inference-8.json` to check the
single-use and shared-use cases on the offline backend. The collective
pricing regression tests include a BF16 weight reshard with a change in
replication factor that requires a final cross-host permutation.

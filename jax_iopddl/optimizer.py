"""Public optimizer, compiled plans and synchronized benchmark results."""

from dataclasses import dataclass, replace
import functools
import json
import math
import os
import gc
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import threading
import time
import warnings

from .model import (
    CostModel,
    CostModelMismatchError,
    CostModelWarning,
    _path,
    calibrate,
    hardware,
    locked,
    shape_of,
)
from .refinement import Coverage, analyze, measure, merge


def GiB(value):
    return int(value * 2**30)


@dataclass(frozen=True)
class SolverResult:
    status: str
    objective: int
    elapsed: float | None
    time_to_best: float | None
    proven_optimal: bool


@dataclass(frozen=True)
class BenchmarkResult:
    samples: tuple[float, ...]
    predicted_time: float

    @property
    def median(self):
        return statistics.median(self.samples)

    @property
    def prediction_error(self):
        return (self.predicted_time - self.median) / self.median

    def summary(self):
        return f"Median {self.median:.6g}s, predicted {self.predicted_time:.6g}s ({self.prediction_error:+.1%})"


@dataclass(frozen=True)
class Plan:
    executable: object
    cost_model: CostModel
    coverage: Coverage
    solver: SolverResult
    predicted_memory: int
    compiled_memory: int
    compile_time: float
    refinement_time: float = 0
    initial_solver: SolverResult | None = None
    crosscut_count: int = 0

    @property
    def predicted_time(self):
        return self.solver.objective / 1e9

    @property
    def input_shardings(self):
        return self.executable.input_shardings

    @property
    def output_shardings(self):
        return self.executable.output_shardings

    def summary(self):
        return (
            f"{self.solver.status}, objective={self.solver.objective} ns, "
            f"predicted={self.predicted_time:.6g}s, compile={self.compile_time:.3f}s, "
            f"time to best={self.solver.time_to_best}s, solver={self.solver.elapsed}s, "
            f"predicted/compiled bytes={self.predicted_memory}/{self.compiled_memory}\n{self.coverage}"
        )

    def _place(self, args, kwargs):
        import jax

        return jax.tree.map(
            lambda x, s: jax.device_put(x, s) if s is not None else x,
            (args, kwargs),
            self.input_shardings,
        )

    def __call__(self, *args, **kwargs):
        args, kwargs = self._place(args, kwargs)
        return self.executable(*args, **kwargs)

    def benchmark(self, *args, warmup=3, iterations=10, **kwargs):
        import jax

        if warmup < 0 or iterations < 1:
            raise ValueError("Invalid benchmark counts")
        args, kwargs = jax.block_until_ready(self._place(args, kwargs))
        samples = []
        for i in range(warmup + iterations):
            start = time.perf_counter()
            jax.block_until_ready(self.executable(*args, **kwargs))
            if i >= warmup:
                samples.append(time.perf_counter() - start)
        result = BenchmarkResult(tuple(samples), self.predicted_time)
        if abs(result.prediction_error) > 0.25:
            warnings.warn(
                result.summary() + "; inspect kernel coverage and final HLO.",
                CostModelWarning,
                stacklevel=2,
            )
        return result


def _solver_binary(solver):
    name = {"cp_sat": "iopddl-openxla-cpsat", "iopddl": "iopddl"}.get(
        str(solver), str(solver)
    )
    candidate = Path(sys.executable).parent / name
    path = (
        candidate
        if Path(name).name == name and os.access(candidate, os.X_OK)
        else shutil.which(name)
    )
    if not path:
        raise FileNotFoundError(
            f"Cannot find {name}. Install the release solver in the active environment."
        )
    return str(Path(path).resolve())


class Optimizer:
    def __init__(
        self,
        mesh,
        cost_model="auto",
        *,
        refine="warn",
        solver="iopddl",
        timeout=60,
        memory_budget=None,
        cache_dir=None,
        dump_dir=None,
        forks=8,
        seed=8,
        fused_int8=False,
        crosscuts=False,
        crosscut_file=None,
    ):
        self.mesh = shape_of(mesh)
        if crosscuts is True:
            crosscuts = "exact"
        if crosscuts is not False and crosscuts not in ("exact", "relaxed", "combined"):
            raise ValueError("crosscuts must be False, True, 'exact', 'relaxed' or 'combined'")
        if crosscuts and crosscut_file is not None:
            raise ValueError("choose either automatic crosscuts or crosscut_file")
        self.crosscuts = crosscuts
        if refine not in ("never", "warn", "auto", "always"):
            raise ValueError("refine must be never, warn, auto or always")
        if not (cost_model == "auto" or isinstance(cost_model, CostModel)):
            raise TypeError("cost_model must be 'auto' or a CostModel")
        if isinstance(cost_model, CostModel) and cost_model.mesh != self.mesh:
            raise CostModelMismatchError(
                f"Calibrated mesh {cost_model.mesh}, requested {self.mesh}"
            )
        if any(type(n) is not int or n <= 0 for n in (timeout, forks, seed)):
            raise ValueError("timeout, forks and seed must be positive integers")
        if solver == "cp_sat" and timeout > 300:
            raise ValueError(
                "The optional native CP-SAT solver supports 1 to 300 seconds"
            )
        if memory_budget is not None and (
            type(memory_budget) is not int or memory_budget < 1
        ):
            raise ValueError("memory_budget must be a positive number of bytes")
        self._config = hardware(self.mesh)
        if isinstance(cost_model, CostModel):
            cost_model.validate(self._config)
        self._auto = cost_model == "auto"
        self._model = None if self._auto else cost_model
        self.refine, self.solver, self.timeout = refine, solver, timeout
        self.forks, self.seed, self.fused_int8 = forks, seed, fused_int8
        self.cache_dir, self.dump_dir = cache_dir, dump_dir
        self.crosscut_file = None if crosscut_file is None else Path(crosscut_file).resolve(strict=True)
        self._cache = _path(self._config, cache_dir)
        import jax
        from jax.sharding import Mesh, AxisType
        import numpy as np

        devices = jax.local_devices(backend="gpu")[: math.prod(self.mesh)]
        self.jax_mesh = Mesh(
            np.array(devices).reshape(self.mesh),
            tuple(f"axis{i}" for i in range(len(self.mesh))),
            (AxisType.Auto,) * len(self.mesh),
        )
        self.memory_budget = memory_budget or int(
            0.95 * min(d.memory_stats()["bytes_limit"] for d in devices)
        )
        self._lock = threading.RLock()

    @property
    def cost_model(self):
        with self._lock:
            if self._model is None:
                self._model = calibrate(
                    self.mesh, cache_dir=self.cache_dir, force=False
                )
            return self._model

    def replace(self, **changes):
        settings = {
            k: getattr(self, k)
            for k in (
                "mesh",
                "refine",
                "solver",
                "timeout",
                "memory_budget",
                "cache_dir",
                "dump_dir",
                "forks",
                "seed",
                "fused_int8",
                "crosscuts",
                "crosscut_file",
            )
        }
        settings["cost_model"] = "auto" if self._auto else self.cost_model
        return type(self)(**(settings | changes))

    def _options(self, model, directory):
        solver = _solver_binary(self.solver)
        env = model.environment()
        if self.crosscut_file is not None:
            env["XLA_AUTO_SHARDING_CROSSCUT_FILE"] = str(self.crosscut_file)
        # Price first so exact matching compares the costs seen by the solver.
        if self.crosscuts:
            env["IOPDDL_CROSSCUT_MODE"] = self.crosscuts
            env["IOPDDL_CROSSCUT_SOLVER"] = solver
            solver = _solver_binary("jax-iopddl-crosscut-solver")
        if self.fused_int8:
            env["IOPDDL_INT8_SOLVER"] = solver
            solver = _solver_binary("jax-iopddl-int8")
        env.update(
            XLA_AUTO_SHARDING_SOLVER="iopddl",
            # Older CUDA plugins still default to pair-dependent memory.
            XLA_AUTO_SHARDING_MODEL_RESHARDING_MEMORY="0",
            XLA_IOPDDL_SOLVER_PATH=solver,
            XLA_IOPDDL_DUMP_DIR=str(directory),
            XLA_IOPDDL_TIMEOUT_SECONDS=str(self.timeout),
            XLA_IOPDDL_NUM_FORKS=str(self.forks),
            XLA_IOPDDL_SEED=str(self.seed),
            XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES=str(self.memory_budget),
        )
        options = dict(
            use_auto_spmd_partitioning=True,
            auto_spmd_partitioning_mesh_shape=self.mesh,
            auto_spmd_partitioning_mesh_ids=tuple(
                d.id for d in self.jax_mesh.devices.flat
            ),
            iopddl_request=json.dumps(env, sort_keys=True),
        )

        if self._config.get("legacy_cuda", {}).get("disable_command_buffers"):
            options["xla_gpu_enable_command_buffer"] = ""
        return options

    def _compile(self, fn, args, kwargs, model, directory):
        import jax
        from jax.sharding import NamedSharding, PartitionSpec

        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "solution.json").exists():
            raise FileExistsError(
                f"Refusing to reuse stale solver output in {directory}"
            )
        leaves, tree = jax.tree.flatten((args, kwargs))
        if not leaves:
            raise ValueError(
                "At least one array argument is required to carry the mesh"
            )
        # Give Shardy a mesh even when every input is an unplaced shape struct.
        # Preserve explicitly supplied mesh annotations and let XLA choose
        # layouts for the remaining inputs.
        specs = []
        anchored = False
        for x in leaves:
            aval = jax.typeof(x) if not isinstance(x, jax.ShapeDtypeStruct) else x
            sharding = getattr(x, "sharding", None)
            if isinstance(sharding, NamedSharding):
                if sharding.mesh != self.jax_mesh:
                    raise CostModelMismatchError(
                        "Use optimizer.jax_mesh for named input shardings"
                    )
                anchored = True
            else:
                sharding = None
            specs.append(
                jax.ShapeDtypeStruct(
                    aval.shape, aval.dtype, sharding=sharding, weak_type=aval.weak_type
                )
            )
        if not anchored:
            i = min(range(len(specs)), key=lambda i: specs[i].size)
            specs[i] = specs[i].update(
                sharding=NamedSharding(self.jax_mesh, PartitionSpec())
            )
        a, kw = tree.unflatten(specs)
        with jax.set_mesh(self.jax_mesh):
            executable = (
                jax.jit(fn, compiler_options=self._options(model, directory))
                .lower(*a, **kw)
                .compile()
            )
        solution = json.loads((directory / "solution.json").read_text())
        if solution.get("status") not in ("feasible", "optimal"):
            raise RuntimeError(f"Unusable solver status: {solution.get('status')}")
        solver = SolverResult(
            solution.get("native_status", solution["status"]),
            int(solution["objective"]),
            solution.get("native_elapsed_seconds", solution.get("elapsed_seconds")),
            solution.get("time_to_best_seconds"),
            solution.get("proven_optimal", False)
            or solution.get("native_status") == "OPTIMAL",
        )
        memory = executable.memory_analysis()
        peak = (
            memory.argument_size_in_bytes
            + memory.temp_size_in_bytes
            + max(0, memory.output_size_in_bytes - memory.alias_size_in_bytes)
        )
        hlo = directory / "final.hlo"
        hlo.write_text(executable.as_text())
        cov = analyze(hlo, model)
        count = 0
        if self.crosscuts:
            count = len(json.loads((directory / "crosscuts.json").read_bytes())["links"])
        elif self.crosscut_file:
            with self.crosscut_file.open("rb") as stream:
                stream.readline()
                count = int(stream.readline())
        return Plan(executable, model, cov, solver, int(solution["max_usage"]), peak, 0,
                    crosscut_count=count)

    def compile(self, fn, *args, **kwargs):
        with self._lock, tempfile.TemporaryDirectory(prefix="iopddl-plan-") as tmp:
            directory = Path(self.dump_dir or tmp).resolve()
            if (directory / "solution.json").exists():
                directory = Path(tempfile.mkdtemp(prefix="compile-", dir=directory))
            model = self.cost_model
            if self._auto and self._cache.exists():
                model = CostModel.load(self._cache)
                model.validate(self._config)
                self._model = model
            start = time.perf_counter()
            initial = self._compile(fn, args, kwargs, model, directory)
            cov = initial.coverage
            if self.refine == "warn" and (
                cov.needs_refinement or cov.skipped or cov.unmeasured_collectives
            ):
                warnings.warn(
                    f"{cov}. Use refine='auto' for supported GEMMs.",
                    CostModelWarning,
                    stacklevel=2,
                )
            plan = initial
            if (self.refine == "always" and cov.shapes) or (
                self.refine == "auto" and cov.needs_refinement
            ):
                shapes = (
                    cov.shapes
                    if self.refine == "always"
                    else cov.missing + cov.unstable
                )
                first_solver = initial.solver
                del initial, plan
                gc.collect()
                t = time.perf_counter()
                samples = measure(shapes)
                # Explicit models remain independent snapshots. Only share the
                # new primitive measurements, not user-provided cost overrides.
                updated = merge(model, samples)
                with locked(self._cache):
                    if self._cache.exists():
                        latest = CostModel.load(self._cache)
                        latest.validate(self._config)
                        merged = merge(latest, samples)
                        merged.save(self._cache)
                        if self._auto:
                            updated = merged
                    elif self._auto:
                        updated.save(self._cache)
                self._model = updated
                duration = time.perf_counter() - t
                plan = self._compile(fn, args, kwargs, updated, directory / "refined")
                plan = replace(
                    plan, refinement_time=duration, initial_solver=first_solver
                )
            if self.refine in ("auto", "always") and (
                plan.coverage.needs_refinement
                or plan.coverage.unmeasured_collectives
                or plan.coverage.skipped
            ):
                warnings.warn(
                    f"Remaining calibration gaps: {plan.coverage}",
                    CostModelWarning,
                    stacklevel=2,
                )
            if plan.compiled_memory > self.memory_budget:
                raise MemoryError(
                    f"Compiled {plan.compiled_memory} bytes exceeds budget {self.memory_budget}"
                )
            if plan.compiled_memory > plan.predicted_memory:
                warnings.warn(
                    "Compiled memory exceeds the solver estimate",
                    CostModelWarning,
                    stacklevel=2,
                )
            return replace(plan, compile_time=time.perf_counter() - start)

    def jit(self, fn):
        import jax

        plans = {}

        @functools.wraps(fn)
        def run(*args, **kwargs):
            leaves, tree = jax.tree.flatten((args, kwargs))
            signature = (
                tree,
                tuple(
                    (a.shape, a.dtype, a.weak_type, getattr(x, "sharding", None))
                    for x in leaves
                    for a in [jax.typeof(x)]
                ),
            )
            with self._lock:
                if signature not in plans:
                    plans[signature] = self.compile(fn, *args, **kwargs)
                run.plan = plans[signature]
            return plans[signature](*args, **kwargs)

        run.plan = None
        return run

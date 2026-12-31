"""Public optimizer, compiled plans and synchronized benchmark results."""

from dataclasses import asdict, dataclass, replace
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
from .staged import Assignment, ShardingProblem, graph_digest, validate_assignment
from .target import CudaTarget


def GiB(value):
    return int(value * 2**30)


@dataclass(frozen=True)
class SolverResult:
    status: str
    objective: int
    elapsed: float | None
    time_to_best: float | None
    proven_optimal: bool
    objective_offset: int | None = None

    @property
    def reported_objective(self):
        """Solver score with the graph-wide normalization constant removed."""
        return self.objective - (self.objective_offset or 0)


def _objective_offset(directory):
    path = directory / "objective-offset"
    return int(path.read_text()) if path.is_file() else None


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
    cost_model: CostModel | None
    coverage: Coverage
    solver: SolverResult
    predicted_memory: int
    compiled_memory: int
    compile_time: float
    refinement_time: float = 0
    initial_solver: SolverResult | None = None
    crosscut_count: int = 0
    assignment: Assignment | None = None

    @property
    def predicted_time(self):
        return self.solver.reported_objective / 1e9

    @property
    def input_shardings(self):
        return self.executable.input_shardings

    @property
    def output_shardings(self):
        return self.executable.output_shardings

    def summary(self):
        return (
            f"{self.solver.status}, objective={self.solver.reported_objective} ns, "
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
    name = str(solver)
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
        mesh=None,
        cost_model="auto",
        *,
        target=None,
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
        if target is not None and not isinstance(target, CudaTarget):
            raise TypeError("target must be a CudaTarget")
        saved_target = cost_model.target if isinstance(cost_model, CostModel) else None
        if target is not None and saved_target is not None and target != saved_target:
            raise CostModelMismatchError("Explicit CUDA target differs from the calibration")
        self.target = target or saved_target
        if mesh is None:
            if self.target is not None:
                mesh = self.target.mesh
            elif isinstance(cost_model, CostModel):
                mesh = cost_model.mesh
            else:
                import jax

                mesh = (len(jax.local_devices(backend="gpu")),)
        self.mesh = shape_of(mesh)
        if self.target is not None and self.target.mesh != self.mesh:
            raise CostModelMismatchError("CUDA target mesh differs from the requested mesh")
        if crosscuts is True:
            crosscuts = "exact"
        if crosscuts is not False and crosscuts not in ("exact", "relaxed", "combined"):
            raise ValueError("crosscuts must be False, True, 'exact', 'relaxed' or 'combined'")
        if crosscuts and crosscut_file is not None:
            raise ValueError("choose either automatic crosscuts or crosscut_file")
        self.crosscuts = crosscuts
        if refine not in ("never", "warn", "auto", "always"):
            raise ValueError("refine must be never, warn, auto or always")
        if cost_model is not None and cost_model != "auto" and not isinstance(cost_model, CostModel):
            raise TypeError("cost_model must be None, 'auto', or a CostModel")
        if isinstance(cost_model, CostModel) and cost_model.mesh != self.mesh:
            raise CostModelMismatchError(
                f"Calibrated mesh {cost_model.mesh}, requested {self.mesh}"
            )
        if any(type(n) is not int or n <= 0 for n in (timeout, forks, seed)):
            raise ValueError("timeout, forks and seed must be positive integers")
        if solver == "cp_sat" and fused_int8:
            raise ValueError("For CP-SAT, load INT8 prices in the CostModel")
        if memory_budget is not None and (
            type(memory_budget) is not int or memory_budget < 1
        ):
            raise ValueError("memory_budget must be a positive number of bytes")
        self._auto = cost_model == "auto" and target is None
        self._model = cost_model if isinstance(cost_model, CostModel) else None
        self.refine, self.solver, self.timeout = refine, solver, timeout
        self.forks, self.seed, self.fused_int8 = forks, seed, fused_int8
        self.cache_dir, self.dump_dir = cache_dir, dump_dir
        self.crosscut_file = None if crosscut_file is None else Path(crosscut_file).resolve(strict=True)
        self._config = self._cache = self._live_mesh = None
        self.memory_budget = memory_budget
        if self.memory_budget is None and self.target is not None:
            self.memory_budget = int(0.95 * self.target.allocator_bytes)
        self._lock = threading.RLock()
        if self.target is None:
            self._init_live()

    def _mesh(self, devices):
        from jax.sharding import Mesh, AxisType
        import numpy as np

        names = self.target.axis_names if self.target else tuple(f"axis{i}" for i in range(len(self.mesh)))
        return Mesh(np.array(devices).reshape(self.mesh), names, (AxisType.Auto,) * len(self.mesh))

    def _init_live(self):
        if self._live_mesh is not None:
            return
        import jax

        config = hardware(self.mesh)
        devices = jax.local_devices(backend="gpu")[:math.prod(self.mesh)]
        if self.target is not None:
            self.target.validate_devices(devices)
            devices = [devices[i] for i in self.target.device_ids]
        if self._model is not None:
            self._model.validate(config)
        self.memory_budget = self.memory_budget or int(
            0.95 * min(d.memory_stats()["bytes_limit"] for d in devices)
        )
        self._config = config
        self._cache = _path(config, self.cache_dir)
        self._live_mesh = self._mesh(devices)

    @property
    def jax_mesh(self):
        self._init_live()
        return self._live_mesh

    @property
    def cost_model(self):
        with self._lock:
            if self._model is None and self._auto:
                self._init_live()
                self._model = calibrate(
                    self.mesh, cache_dir=self.cache_dir, force=False
                )
            return self._model

    def replace(self, **changes):
        settings = {
            k: getattr(self, k)
            for k in (
                "mesh",
                "target",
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
        env = Optimizer._prices(model)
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
            XLA_IOPDDL_NORMALIZATION_OUT=str(directory / "objective-offset"),
            XLA_IOPDDL_TIMEOUT_SECONDS=str(self.timeout),
            XLA_IOPDDL_NUM_FORKS=str(self.forks),
            XLA_IOPDDL_SEED=str(self.seed),
            XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES=str(self.memory_budget),
        )
        return Optimizer._compiler_options(self.jax_mesh, env, self._config, self.mesh)

    @staticmethod
    def _prices(model):
        return model.environment() if model is not None else {"XLA_AUTO_SHARDING_COST_MODEL": "legacy"}

    @staticmethod
    def _compiler_options(mesh, env, config, shape):
        options = dict(
            use_auto_spmd_partitioning=True,
            auto_spmd_partitioning_mesh_shape=shape,
            auto_spmd_partitioning_mesh_ids=tuple(d.id for d in mesh.devices.flat),
            iopddl_request=json.dumps(env, sort_keys=True),
        )
        if (config or {}).get("legacy_cuda", {}).get("disable_command_buffers"):
            options["xla_gpu_enable_command_buffer"] = ""
        return options

    def _lower(self, fn, args, kwargs, mesh, options):
        import jax
        from jax.sharding import NamedSharding, PartitionSpec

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
                if sharding.mesh != mesh:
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
                sharding=NamedSharding(mesh, PartitionSpec())
            )
        a, kw = tree.unflatten(specs)
        with jax.set_mesh(mesh):
            return jax.jit(fn, compiler_options=options).lower(*a, **kw)

    def _compile(self, fn, args, kwargs, model, directory):
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "solution.json").exists():
            raise FileExistsError(f"Refusing to reuse stale solver output in {directory}")
        if self.solver == "cp_sat":
            return self._compile_cp_sat(fn, args, kwargs, model, directory)
        mesh = self.jax_mesh
        executable = self._lower(fn, args, kwargs, mesh, self._options(model, directory)).compile()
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
            _objective_offset(directory),
        )
        peak = self._compiled_peak(executable)
        cov = self._coverage(executable, model, directory)
        count = 0
        if self.crosscuts:
            count = len(json.loads((directory / "crosscuts.json").read_bytes())["links"])
        elif self.crosscut_file:
            with self.crosscut_file.open("rb") as stream:
                stream.readline()
                count = int(stream.readline())
        assignment = None
        graph_path = directory / "problem.json"
        if graph_path.is_file():
            graph = graph_path.read_bytes()
            vector = tuple(solution["strategies"])
            score, live = validate_assignment(json.loads(graph)["problem"], vector)
            pairs = self._read_pairs(self.crosscut_file) if self.crosscut_file else ()
            assignment = Assignment(vector, graph_digest(graph), score, live, self.mesh, pairs, solver.objective_offset)
        return Plan(executable, model, cov, solver, int(solution["max_usage"]), peak, 0,
                    crosscut_count=count, assignment=assignment)

    def _compile_cp_sat(self, fn, args, kwargs, model, directory):
        problem = self.export(fn, *args, **kwargs)
        result = problem.solve(solver="cp_sat", seed=self.seed, timeout=self.timeout,
                               log_dir=directory / "solve")
        result.save(directory / "solve-result.json")
        if result.exit_code or result.returned is None:
            raise RuntimeError(f"Unusable CP-SAT result: {result.status}; see {directory / 'solve'}")
        assignment = result.returned.assignment
        plan = self._replay(fn, args, kwargs, assignment, model, directory)
        best = result.checkpoints[self.timeout]
        published_at = (best.published_at if best and best.assignment.objective == assignment.objective
                        else None)
        return replace(plan, solver=SolverResult(
            result.status, assignment.objective, result.elapsed, published_at, result.proven_optimal,
            assignment.objective_offset,
        ))

    @staticmethod
    def _compiled_peak(executable):
        memory = executable.memory_analysis()
        return (memory.argument_size_in_bytes + memory.temp_size_in_bytes
                + max(0, memory.output_size_in_bytes - memory.alias_size_in_bytes))

    @staticmethod
    def _coverage(executable, model, directory):
        hlo = directory / "final.hlo"
        hlo.write_text(executable.as_text())
        if model is None or "kernel" not in model.profile:
            return Coverage(0, 0, 0, (), (), (), 0, ())
        return analyze(hlo, model)

    @staticmethod
    def _read_pairs(path):
        with Path(path).open("rb") as stream:
            stream.readline()
            count = int(stream.readline())
            pairs = tuple(tuple(map(int, row.split())) for row in stream)
        if count != len(pairs):
            raise ValueError("Malformed crosscut file")
        return pairs

    @staticmethod
    def _replicate_args(args, mesh, indices):
        import jax
        from jax.sharding import NamedSharding, PartitionSpec

        packed = list(args)
        sharding = NamedSharding(mesh, PartitionSpec())

        def replicate(value):
            aval = value if isinstance(value, jax.ShapeDtypeStruct) else jax.typeof(value)
            return jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=sharding,
                                      weak_type=aval.weak_type)

        for i in indices:
            packed[i] = jax.tree.map(replicate, packed[i])
        return tuple(packed)

    def export(self, fn, *args, replicated_args=(), **kwargs):
        """Export the priced graph and native XLA request without running a solver."""
        from ._compiler import RequestExported
        from .crosscuts import _roles, match, write_crosscuts

        if self.fused_int8:
            raise ValueError("Offline request export needs prices defined in the CostModel")
        with self._lock, tempfile.TemporaryDirectory(prefix="iopddl-export-") as work:
            folder = Path(work)
            model = self.cost_model
            target = self.target or (model.target if model else None)
            mesh = self._mesh(target.offline_devices()) if target else self.jax_mesh
            args = self._replicate_args(args, mesh, replicated_args)
            env = self._prices(model)
            env.update(XLA_AUTO_SHARDING_SOLVER="ortools",
                       XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES=str(self.memory_budget))
            if target:
                env["IOPDDL_OFFLINE_TARGET"] = json.dumps(asdict(target))
            config = model.profile.get("hardware") if model else None
            if config is None:
                config = self._config

            def export_pass(name, links=None, collect_hlo=False):
                root = folder / name
                root.mkdir()
                output = root / "request.pb"
                settings = env | {
                    "XLA_IOPDDL_REQUEST_OUT": str(output), "XLA_IOPDDL_DUMP_DIR": str(root),
                    "XLA_IOPDDL_NORMALIZATION_OUT": str(root / "objective-offset"),
                }
                if links:
                    settings["XLA_AUTO_SHARDING_CROSSCUT_FILE"] = str(links)
                if collect_hlo:
                    settings["IOPDDL_EXPORT_HLO"] = "1"
                options = self._compiler_options(mesh, settings, config, self.mesh)
                try:
                    self._lower(fn, args, kwargs, mesh, options).compile()
                except RequestExported:
                    return output.with_suffix(".pb.json"), output
                raise RuntimeError("The installed JAX compiler did not export a native request")

            links = self.crosscut_file
            pairs = self._read_pairs(links) if links else ()
            if self.crosscuts:
                graph, untied_request = export_pass("untied", collect_hlo=True)
                hlo, = (graph.parent / "xla_dump").glob("*before_auto_spmd_sharding.txt")
                doc = json.loads(graph.read_bytes())
                roles = _roles(doc["reference_plan"], hlo, r"(?:^|[_.])(?:layers?|blocks?)[_.]+(\d+)[_.]")
                pairs = tuple(map(tuple, match(doc, roles,
                                             mode="relaxed" if self.crosscuts == "combined" else self.crosscuts,
                                             period=1 if self.crosscuts == "combined" else 2)))
                if not pairs:
                    return ShardingProblem(graph.read_bytes(), untied_request.read_bytes(), self.mesh,
                                           objective_offset=_objective_offset(graph.parent))
                links = folder / "crosscuts.links"
                write_crosscuts(graph, links, pairs)
            graph, request = export_pass("problem", links)
            return ShardingProblem(graph.read_bytes(), request.read_bytes(), self.mesh, pairs,
                                   _objective_offset(graph.parent))

    def replay(self, fn, *args, assignment, compiled_memory_budget=None, replicated_args=(), **kwargs):
        """Compile a saved assignment on the live mesh, without searching again."""
        with self._lock, tempfile.TemporaryDirectory(prefix="iopddl-replay-") as work:
            plan = self._replay(fn, args, kwargs, assignment, self.cost_model,
                                Path(work), replicated_args=replicated_args)
            cap = self.memory_budget if compiled_memory_budget is None else compiled_memory_budget
            if plan.compiled_memory > cap:
                raise MemoryError(f"Compiled {plan.compiled_memory} bytes exceeds budget {cap}")
            return plan

    def _replay(self, fn, args, kwargs, assignment, model, folder, *, replicated_args=()):
        if assignment.mesh != self.mesh:
            raise CostModelMismatchError("Assignment mesh differs from the replay mesh")
        mesh = self.jax_mesh
        args = self._replicate_args(args, mesh, replicated_args)
        path = folder / "assignment.json"
        assignment.save(path)
        env = self._prices(model)
        env.update(
            XLA_AUTO_SHARDING_SOLVER="iopddl",
            XLA_IOPDDL_SOLVER_PATH=_solver_binary("jax-iopddl-replay"),
            XLA_IOPDDL_DUMP_DIR=str(folder),
            XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES=str(self.memory_budget),
            IOPDDL_REPLAY_ASSIGNMENT=str(path),
        )
        if self.target:
            env["IOPDDL_REPLAY_ALLOCATOR_BYTES"] = str(self.target.allocator_bytes)
        if assignment.crosscuts:
            links = folder / "pairs.txt"
            links.write_text(str(len(assignment.crosscuts)) + "\n" +
                             "".join(f"{a} {b}\n" for a, b in assignment.crosscuts))
            env["XLA_IOPDDL_REPLAY_CROSSCUT_PAIRS"] = str(links)
        options = self._compiler_options(mesh, env, self._config, self.mesh)
        start = time.perf_counter()
        executable = self._lower(fn, args, kwargs, mesh, options).compile()
        peak = self._compiled_peak(executable)
        return Plan(executable, model, self._coverage(executable, model, folder),
                    SolverResult("feasible", assignment.objective, None, None, False,
                                 assignment.objective_offset),
                    assignment.live_peak_bytes, peak, time.perf_counter() - start,
                    crosscut_count=len(assignment.crosscuts), assignment=assignment)

    def compile(self, fn, *args, **kwargs):
        with self._lock, tempfile.TemporaryDirectory(prefix="iopddl-plan-") as tmp:
            directory = Path(self.dump_dir or tmp).resolve()
            if (directory / "solution.json").exists() or (directory / "solve").exists():
                directory = Path(tempfile.mkdtemp(prefix="compile-", dir=directory))
            self._init_live()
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

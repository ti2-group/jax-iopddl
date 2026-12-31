"""Portable solver inputs, timed incumbents, and replayable strategy vectors."""

from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

INFINITY = 10**18


def graph_digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_assignment(problem, strategies):
    """Independently check original strategy domains, hard pairs and live bytes."""
    from collections import defaultdict

    nodes, edges = problem["nodes"], problem["edges"]
    if len(strategies) != len(nodes["costs"]):
        raise ValueError("Strategy vector length differs from the graph")
    score, delta = 0, defaultdict(int)
    for i, index in enumerate(strategies):
        choices = nodes["costs"][i]
        if type(index) is not int or not 0 <= index < len(choices) or choices[index] >= INFINITY:
            raise ValueError(f"Forbidden strategy for node {i}")
        score += choices[index]
        a, b = nodes["intervals"][i]
        if a < b:
            size = nodes["usages"][i][index]
            delta[a] += size
            delta[b] -= size
    for (a, b), costs in zip(edges["nodes"], edges["costs"], strict=True):
        cost = costs[strategies[a] * len(nodes["costs"][b]) + strategies[b]]
        if cost >= INFINITY:
            raise ValueError(f"Forbidden strategy pair {a}, {b}")
        score += cost
    peak = live = 0
    for point in sorted(delta):
        live += delta[point]
        peak = max(peak, live)
    if peak > problem["usage_limit"]:
        raise ValueError("Assignment exceeds the exact live-node memory limit")
    return score, peak


@dataclass(frozen=True)
class Assignment:
    """Original strategy indices bound to the exact exported graph."""

    strategies: tuple[int, ...]
    graph_sha256: str
    objective: int
    live_peak_bytes: int
    mesh: tuple[int, ...]
    crosscuts: tuple[tuple[int, int], ...] = ()
    objective_offset: int | None = None

    @property
    def reported_objective(self):
        """Solver score with the graph-wide normalization constant removed."""
        return self.objective - (self.objective_offset or 0)

    def __post_init__(self):
        if self.objective_offset is not None and (
            type(self.objective_offset) is not int or self.objective_offset < 0
        ):
            raise ValueError("Invalid objective normalization offset")
        for name in ("strategies", "mesh"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "crosscuts", tuple(map(tuple, self.crosscuts)))

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), separators=(",", ":")) + "\n")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class Checkpoint:
    published_at: float
    assignment: Assignment


@dataclass(frozen=True)
class ShardingResult:
    status: str
    elapsed: float
    first_feasible: float | None
    checkpoints: dict[int, Checkpoint | None]
    returned: Checkpoint | None
    proven_optimal: bool = False
    rejected_vectors: int = 0
    exit_code: int = 0
    solver_bound: float | None = None

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        fields = json.loads(Path(path).read_text())

        def checkpoint(row):
            return Checkpoint(row["published_at"], Assignment(**row["assignment"])) if row else None

        fields["checkpoints"] = {int(k): checkpoint(v) for k, v in fields["checkpoints"].items()}
        fields["returned"] = checkpoint(fields["returned"])
        return cls(**fields)


@dataclass(frozen=True)
class ShardingProblem:
    """A priced graph and its corresponding native XLA request."""

    graph: bytes = field(repr=False)
    request: bytes = field(repr=False)
    mesh: tuple[int, ...]
    crosscuts: tuple[tuple[int, int], ...] = ()
    objective_offset: int | None = None

    def save(self, directory):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        (root / "problem.json").write_bytes(self.graph)
        (root / "request.pb").write_bytes(self.request)
        (root / "manifest.json").write_text(json.dumps({
            "version": 1, "mesh": self.mesh, "crosscuts": self.crosscuts,
            "graph_sha256": graph_digest(self.graph), "request_sha256": graph_digest(self.request),
            "objective_offset": self.objective_offset,
        }) + "\n")

    @classmethod
    def load(cls, directory):
        root = Path(directory)
        manifest = json.loads((root / "manifest.json").read_text())
        graph, request = (root / "problem.json").read_bytes(), (root / "request.pb").read_bytes()
        if (manifest["version"] != 1 or graph_digest(graph) != manifest["graph_sha256"]
                or graph_digest(request) != manifest["request_sha256"]):
            raise ValueError("Invalid sharding problem manifest or input hash")
        return cls(graph, request, tuple(manifest["mesh"]), tuple(map(tuple, manifest["crosscuts"])),
                   manifest.get("objective_offset"))

    def solve(self, *, solver="iopddl", seed=1, timeout=300, workers=8, checkpoints=None,
              log_dir=None):
        """Run one cold CPU search and recover feasible snapshots by search-clock cutoff."""
        if solver not in ("iopddl", "cp_sat"):
            raise ValueError("solver must be iopddl or cp_sat")
        if any(type(n) is not int or n < 1 for n in (seed, timeout, workers)):
            raise ValueError("seed, timeout and workers must be positive integers")
        cutoffs = tuple(checkpoints) if checkpoints is not None else (timeout,)
        if (len(set(cutoffs)) != len(cutoffs)
                or any(type(c) is not int or not 0 < c <= timeout for c in cutoffs)):
            raise ValueError("Checkpoints must be distinct positive seconds within the timeout")
        if solver == "iopddl" and any(c != timeout for c in cutoffs):
            raise ValueError("IOPDDL currently records its final strategy and its first publication time")
        with tempfile.TemporaryDirectory(prefix="iopddl-solve-") as scratch:
            root = Path(log_dir).resolve() if log_dir is not None else Path(scratch)
            if log_dir is not None:
                root.mkdir(parents=True, exist_ok=False)
            document = json.loads(self.graph)
            problem = document["problem"]
            if solver == "cp_sat":
                return self._cp_sat(root, problem, seed, timeout, workers, cutoffs)
            mode = document.get("cost_model", {}).get("mode", "legacy")
            return self._iopddl(root, problem, seed, timeout, workers, cutoffs, mode)

    def _checkpoint(self, t, choices, problem):
        score, peak = validate_assignment(problem, choices)
        return Checkpoint(t, Assignment(tuple(choices), graph_digest(self.graph), score, peak,
                                        self.mesh, self.crosscuts, self.objective_offset))

    def _iopddl(self, root, problem, seed, timeout, workers, cutoffs, mode):
        from .optimizer import _solver_binary

        (root / "input.json").write_bytes(self.graph)
        start = time.monotonic()
        command = [_solver_binary("iopddl"), "input.json", str(timeout), "-s", str(seed),
                   "-j", str(workers), "-q", "--solution-out", "solution.json"]
        with (root / "solve.log").open("wb") as stream:
            result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, XLA_AUTO_SHARDING_COST_MODEL=mode))
        elapsed = time.monotonic() - start
        path = root / "solution.json"
        if not path.exists():
            return ShardingResult("interrupted", elapsed, None, dict.fromkeys(cutoffs),
                                  None, exit_code=result.returncode)
        solution = json.loads(path.read_text())
        status = solution["status"]
        best = first = None
        if status in ("feasible", "optimal"):
            best = self._checkpoint(solution["time_to_best_seconds"], solution["strategies"], problem)
            if (best.assignment.objective, best.assignment.live_peak_bytes) != (
                    int(solution["objective"]), solution["max_usage"]):
                raise ValueError("IOPDDL reported a different objective or memory peak")
            match = re.search(r"^# Cost: .*? ([0-9.]+) s .*hard_violations=0$",
                              (root / "solve.log").read_text(errors="replace"), re.MULTILINE)
            first = float(match[1]) if match else None
        return ShardingResult(status, solution.get("elapsed_seconds", elapsed), first,
                              dict.fromkeys(cutoffs, best), best, solution.get("proven_optimal", False),
                              exit_code=result.returncode)

    def _cp_sat(self, root, problem, seed, timeout, workers, cutoffs):
        import jaxlib

        runner = Path(jaxlib.__file__).with_name("iopddl_request_runner")
        if not os.access(runner, os.X_OK):
            raise FileNotFoundError("Install the matching jaxlib wheel with iopddl_request_runner")
        (root / "request.pb").write_bytes(self.request)
        command = [str(runner), "request.pb", str(seed), str(workers), str(timeout)]
        start = time.monotonic()
        with (root / "solve.log").open("wb") as stream:
            proc = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - start
        return_path = root / "return.tsv"
        status, bound = "interrupted", None
        if return_path.is_file():
            status, stamp, value, _ = return_path.read_text().split()
            elapsed = float(stamp)
            value = float(value)
            bound = value if math.isfinite(value) else None

        best = dict.fromkeys(cutoffs)
        returned = first = None
        rejected, last_stamp = 0, 0.0
        events, data = root / "events.tsv", root / "incumbents.bin"
        if events.is_file() and data.is_file():
            n = len(problem["nodes"]["costs"])
            score_vector = _journal_scorer(problem)
            digest = graph_digest(self.graph)
            with events.open() as journal, data.open("rb") as vectors:
                for i, line in enumerate(journal):
                    fields = line.split()
                    if len(fields) != 4:
                        break
                    index, stamp, _, final = fields
                    vector = vectors.read(n)
                    if len(vector) != n:
                        break
                    if int(index) != i:
                        raise ValueError("Out-of-order incumbent journal")
                    stamp = float(stamp)
                    last_stamp = stamp
                    try:
                        score, peak = score_vector(vector)
                    except ValueError:
                        rejected += 1
                        continue
                    record = Checkpoint(stamp, Assignment(tuple(vector), digest, score, peak,
                                                          self.mesh, self.crosscuts, self.objective_offset))
                    if final == "1":
                        returned = record
                        continue
                    if first is None:
                        first = stamp
                    for checkpoint, incumbent in best.items():
                        if stamp <= checkpoint and (incumbent is None or score < incumbent.assignment.objective):
                            best[checkpoint] = record
        if proc.returncode:
            best = {c: record if c <= last_stamp else None for c, record in best.items()}
        for record in [*best.values(), returned]:
            if record and validate_assignment(problem, record.assignment.strategies) != (
                record.assignment.objective, record.assignment.live_peak_bytes
            ):
                raise ValueError("Journal score differs from the exact graph objective")
        return ShardingResult(status, elapsed, first, best, returned, status == "MPSOLVER_OPTIMAL",
                              rejected, proc.returncode, bound)


def _journal_scorer(problem):
    """Vectorized audit for large journals, retaining integer-exact sums."""
    import numpy as np

    def flatten(rows):
        offsets = np.cumsum([0, *map(len, rows[:-1])], dtype=np.int64)
        values = np.fromiter((value for row in rows for value in row), dtype=np.int64)
        return offsets, values

    nodes, edges = problem["nodes"], problem["edges"]
    if (sum(map(max, nodes["usages"])) >= 2**53 or
            sum(max((abs(v) for v in row if v < INFINITY), default=0)
                for row in nodes["costs"] + edges["costs"]) >= 2**63):
        return lambda payload: validate_assignment(problem, tuple(payload))
    domains = np.array(list(map(len, nodes["costs"])))
    ni, nc = flatten(nodes["costs"])
    ei, ec = flatten(edges["costs"])
    _, usage = flatten(nodes["usages"])
    start, end = np.asarray(nodes["intervals"], dtype=np.int64).T
    if not len(edges["nodes"]):
        return lambda payload: validate_assignment(problem, tuple(payload))
    u, v = np.asarray(edges["nodes"], dtype=np.int64).T
    active = start < end
    length = max(int(end.max()), int(start.max())) + 1

    def score(payload):
        x = np.frombuffer(payload, dtype=np.uint8).astype(np.int64)
        if np.any(x >= domains):
            raise ValueError("Strategy outside its domain")
        n = nc[ni + x]
        e = ec[ei + x[u] * domains[v] + x[v]]
        if n.max() >= INFINITY or e.max() >= INFINITY:
            raise ValueError("Forbidden node or pair")
        used = usage[ni + x][active]
        delta = (np.bincount(start[active], weights=used, minlength=length)
                 - np.bincount(end[active], weights=used, minlength=length))
        peak = int(delta.cumsum().max())
        if peak > problem["usage_limit"]:
            raise ValueError("Exact memory cap exceeded")
        return int(n.sum()) + int(e.sum()), peak

    return score


def replay_solver():
    """Wheel-owned external solver hook. Checks identity before returning a vector."""
    graph = Path(sys.argv[1]).read_bytes()
    assignment = Assignment.load(os.environ["IOPDDL_REPLAY_ASSIGNMENT"])
    if graph_digest(graph) != assignment.graph_sha256:
        raise ValueError("Replay compiler graph differs from the saved assignment")
    exact = validate_assignment(json.loads(graph)["problem"], assignment.strategies)
    if exact != (assignment.objective, assignment.live_peak_bytes):
        raise ValueError("Replay score differs from the saved assignment")
    output = Path(sys.argv[sys.argv.index("--solution-out") + 1])
    output.write_text(json.dumps({
        "schema_version": 2, "status": "feasible", "strategies": assignment.strategies,
        "objective": str(assignment.objective), "max_usage": assignment.live_peak_bytes,
    }) + "\n")

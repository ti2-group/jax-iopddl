"""Measure independent GEMMs selected from the compiled graph, never model runtimes."""

from collections import Counter
from dataclasses import dataclass
import math
import re
import statistics
import time

from .analyze_compiled_hlo_mnk import extract, coverage as nearest
from .analyze_postcompiled_cost import (
    COLLECTIVE,
    computation_multipliers,
    group_size,
    output_bytes,
)
from .model import CostModel

DTYPES = {"bf16": "bfloat16", "f16": "float16", "f32": "float32", "s8": "int8"}


def key(row):
    return (
        row["dtype"],
        row["m"],
        row["n"],
        row["k"],
        row.get("lhs_contracting_last", True),
        row.get("rhs_contracting_last", False),
    )


def merge(model, samples):
    data = model.profile
    table = {key(row): row for row in data["kernel"]["gemm_samples"]}
    table.update((key(row), row) for row in samples)
    data["kernel"]["gemm_samples"] = list(table.values())
    return CostModel.from_profile(data)


def measure(shapes, warmup=3, iterations=9):
    import jax
    import jax.numpy as jnp

    rows = []
    device = jax.local_devices(backend="gpu")[0]
    with jax.default_device(device):
        for dtype, m, n, k, lhs_last, rhs_last in sorted(set(shapes)):
            if dtype not in DTYPES.values():
                raise ValueError(f"Unsupported GEMM type {dtype}")
            lhs = jnp.ones((m, k) if lhs_last else (k, m), dtype=dtype)
            rhs = jnp.ones((n, k) if rhs_last else (k, n), dtype=dtype)

            def gemm(a, b):
                return jax.lax.dot_general(
                    a,
                    b,
                    (((int(lhs_last),), (int(rhs_last),)), ((), ())),
                    preferred_element_type=jnp.int32 if dtype == "int8" else None,
                )

            compiled = jax.jit(gemm).lower(lhs, rhs).compile()
            for _ in range(warmup):
                jax.block_until_ready(compiled(lhs, rhs))
            durations = []
            for _ in range(iterations):
                start = time.perf_counter_ns()
                for _ in range(4):
                    result = compiled(lhs, rhs)
                jax.block_until_ready(result)
                durations.append((time.perf_counter_ns() - start) / 4)
            median = statistics.median(durations)
            rows.append(
                dict(
                    dtype=dtype,
                    m=m,
                    n=n,
                    k=k,
                    lhs_contracting_last=lhs_last,
                    rhs_contracting_last=rhs_last,
                    median_nanoseconds=median,
                    durations_nanoseconds=durations,
                    effective_flop_per_second=2 * m * n * k * 1e9 / median,
                )
            )
            del compiled, lhs, rhs, result
    return rows


@dataclass(frozen=True)
class Coverage:
    exact: float
    interpolated: float
    extrapolated: float
    missing: tuple
    unstable: tuple
    shapes: tuple
    skipped: int
    unmeasured_collectives: tuple

    @property
    def needs_refinement(self):
        return bool(self.missing or self.unstable)

    def __str__(self):
        return (
            f"GEMM cost coverage: exact {self.exact:.1%}, interpolated {self.interpolated:.1%}, "
            f"extrapolated {self.extrapolated:.1%}, {len(self.missing)} missing shapes, "
            f"{len(self.unstable)} noisy, {self.skipped} unsupported calls, "
            f"{len(self.unmeasured_collectives)} uncovered collective groups/sizes"
        )


def analyze(path, model):
    text = path.read_text()
    counts, _ = computation_multipliers(text)
    # A fused dot executes with its caller, including repeated decode steps.
    calls = Counter()
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        if " fusion(" in line and (match := re.search(r"calls=%([\w.-]+)", line)):
            calls[match[1]] += counts.get(i, 0)
    active = 0
    for i, line in enumerate(lines, 1):
        if line.startswith("%") and line.endswith("{"):
            active = calls[line[1:].split(" ", 1)[0]]
        elif line == "}":
            active = 0
        elif active:
            counts[i] = active
    rows, skipped = extract(path, counts, include_fused_dots=True)
    data = model.profile
    kernel = data["kernel"]
    samples = [
        dict(row, lhs_contracting_last=key(row)[4], rhs_contracting_last=key(row)[5])
        for row in kernel["gemm_samples"]
    ]
    known = {key(row): row for row in samples}
    weights = Counter()
    missing, noisy, shapes = [], [], []
    unsupported = len(skipped)
    for (dt, m, n, k, l, r), count in rows.items():
        if dt not in DTYPES or min(m, n, k) <= 0:
            unsupported += count
            continue
        shape = (DTYPES[dt], m, n, k, l, r)
        shapes.append(shape)
        match = nearest(dt, (m, n, k), l, r, samples)
        rate = match["idw_flop_per_second"] if match else kernel["flop_per_second"]
        if shape in known:
            category = "exact"
            times = known[shape].get("durations_nanoseconds", [])
            if len(times) >= 3:
                mid = statistics.median(times)
                if statistics.median(abs(t - mid) for t in times) > 0.15 * mid:
                    noisy.append(shape)
        else:
            missing.append(shape)
            category = (
                "interpolated"
                if match and match["nearest_log2_distance"] <= 1
                else "extrapolated"
            )
        weights[category] += count * 2 * m * n * k / rate
    total = sum(weights.values()) or 1
    gaps = set()
    sizes = data["payload_sizes_bytes"]
    for line in lines:
        if "=" not in line or not (op := COLLECTIVE.search(line)):
            continue
        try:
            extent = group_size(line)
            payload = output_bytes(line, op)
        except (ValueError, KeyError):
            gaps.add((op["kind"], None, None))
            continue
        if op["kind"] == "all-gather":
            payload //= extent
        if op["kind"] == "reduce-scatter":
            payload *= extent
        axes = [
            a
            for a in data["axes"] + data.get("postcompiled_collective_axes", [])
            if a["size"] == extent
        ]
        kind = op["kind"].replace("-", "_")
        if (
            not axes
            or not min(sizes) <= payload <= max(sizes)
            or any(kind not in a["xla_collective_envelopes"] for a in axes)
        ):
            gaps.add((kind, extent, payload))
    return Coverage(
        *(weights[k] / total for k in ("exact", "interpolated", "extrapolated")),
        tuple(missing),
        tuple(noisy),
        tuple(shapes),
        unsupported,
        tuple(sorted(gaps, key=str)),
    )

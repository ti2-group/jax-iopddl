#!/usr/bin/env python3
"""Calibrate mesh collectives with all logical replica groups concurrent."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCHEMA = "jax-shardy-device-calibration"
SCHEMA_VERSION = 3
KINDS = (
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "collective_permute",
)


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take a percentile of an empty sequence")
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def positive_ints(value, name):
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise SystemExit(f"{name} must contain integers") from error
    if not result or any(item <= 0 for item in result):
        raise SystemExit(f"{name} entries must be positive")
    return result


def payload_sizes_bytes(args):
    kib = (positive_ints(args.sizes_kib, "--sizes-kib")
           if args.sizes_kib.strip() else ())
    mib = (positive_ints(args.sizes_mib, "--sizes-mib")
           if args.sizes_mib.strip() else ())
    if not kib and not mib:
        raise SystemExit("at least one collective payload size is required")
    return tuple(sorted(set(
        [value * 1024 for value in kib]
        + [value * 1024 * 1024 for value in mib]
    )))


def axis_groups(items, shape, axis):
    import numpy as np
    array = np.asarray(items, dtype=object).reshape(shape)
    other = shape[:axis] + shape[axis + 1 :]
    groups = []
    for flat in range(math.prod(other)):
        coordinate = list(np.unravel_index(flat, other))
        index = tuple(coordinate[:axis] + [slice(None)] + coordinate[axis:])
        groups.append(list(array[index]))
    return groups


def byte_factor(kind, count):
    if kind == "all_reduce":
        return 2.0 * (count - 1) / count
    if kind in ("all_gather", "reduce_scatter"):
        return (count - 1) / count
    if kind == "all_to_all":
        return (count - 1) / (count * count)
    if kind == "collective_permute":
        # Every participant sends one complete local payload to one peer.
        return 1.0
    raise ValueError(kind)


def fit(samples, factor):
    xs = [factor * sample["bytes"] for sample in samples]
    ys = [sample["median_nanoseconds"] for sample in samples]
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    denominator = sum((value - mean_x) ** 2 for value in xs)
    beta = max(
        0.0,
        sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
        / denominator if denominator else 0.0,
    )
    alpha = max(0.0, mean_y - beta * mean_x)
    residual = sum((y - alpha - beta * x) ** 2
                   for x, y in zip(xs, ys, strict=True))
    total = sum((y - mean_y) ** 2 for y in ys)
    return alpha, beta, 1.0 - residual / total if total else 1.0


def operation(jax, kind, extent, axis_index_groups=None):
    axis = "collective_axis"
    group = ({"axis_index_groups": axis_index_groups}
             if axis_index_groups is not None else {})
    if kind == "all_reduce":
        return lambda value: jax.lax.psum(value, axis, **group)
    if kind == "all_gather":
        return lambda value: jax.lax.all_gather(
            value, axis, axis=0, tiled=True, **group
        )
    if kind == "reduce_scatter":
        return lambda value: jax.lax.psum_scatter(
            value, axis, scatter_dimension=0, tiled=True, **group
        )
    if kind == "all_to_all":
        return lambda value: jax.lax.all_to_all(
            value.reshape((extent, -1)), axis, 0, 0, **group
        ).reshape((-1,))
    if kind == "collective_permute":
        groups = axis_index_groups or [list(range(extent))]
        permutation = [
            (source, members[(index + 1) % len(members)])
            for members in groups
            for index, source in enumerate(members)
        ]
        return lambda value: jax.lax.ppermute(value, axis, permutation)
    raise ValueError(kind)


def topology():
    try:
        return subprocess.run(
            ["nvidia-smi", "topo", "-m"], check=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def measure_kernel_model(jax, device, iterations):
    """Measure dispatch, bandwidth, and Gemma-like local GEMM shapes."""
    import jax.numpy as jnp
    import numpy as np

    def time_compiled(compiled, *operands):
        for _ in range(5):
            jax.block_until_ready(compiled(*operands))
        durations = []
        for _ in range(iterations):
            started = time.perf_counter_ns()
            jax.block_until_ready(compiled(*operands))
            durations.append(time.perf_counter_ns() - started)
        return durations

    with jax.default_device(device):
        scalar = jnp.asarray(1.0, dtype=jnp.float32)
        launch_op = jax.jit(lambda value: value + jnp.float32(1.0))
        launch_durations = time_compiled(launch_op, scalar)

        # One read plus one write of a 256 MiB array is 512 MiB transferred.
        elements = 256 * 1024 * 1024 // np.dtype(np.float32).itemsize
        bandwidth_input = jnp.ones((elements,), dtype=jnp.float32)
        bandwidth_op = jax.jit(lambda value: value + jnp.float32(1.0))
        bandwidth_durations = time_compiled(bandwidth_op, bandwidth_input)
        bytes_moved = elements * np.dtype(np.float32).itemsize * 2
        bandwidth = bytes_moved / (statistics.median(bandwidth_durations) * 1e-9)

        # Include global and plausible 2/4-way local Gemma matrix dimensions.
        gemm_shapes = (
            (2048, 2048, 2048),
            (4096, 2048, 2048),
            (16384, 256, 2048),
            (1024, 2048, 2048),
            (2048, 1024, 2048),
            (2048, 2048, 1024),
            (1024, 1024, 2048),
            (1024, 2048, 1024),
            (2048, 1024, 1024),
            (8192, 256, 2048),
            (16384, 128, 2048),
            (16384, 256, 1024),
        )
        gemm_samples = []
        throughputs = []
        for m, n, k in gemm_shapes:
            lhs = jnp.ones((m, k), dtype=jnp.bfloat16)
            rhs = jnp.ones((k, n), dtype=jnp.bfloat16)
            gemm = jax.jit(lambda left, right: left @ right)
            durations = time_compiled(gemm, lhs, rhs)
            median = statistics.median(durations)
            flops = 2 * m * n * k
            throughput = flops / (median * 1e-9)
            throughputs.append(throughput)
            gemm_samples.append({
                "dtype": "bfloat16", "m": m, "n": n, "k": k,
                "flops": flops, "durations_nanoseconds": durations,
                "median_nanoseconds": median,
                "effective_flop_per_second": throughput,
            })

    return {
        # A lower quartile is conservative while avoiding a single outlier.
        "flop_per_second": percentile(throughputs, 0.25),
        "memory_bytes_per_second": bandwidth,
        "launch_nanoseconds": statistics.median(launch_durations),
        "gemm_samples": gemm_samples,
        "memory_bandwidth_sample": {
            "bytes_moved": bytes_moved,
            "durations_nanoseconds": bandwidth_durations,
            "effective_bytes_per_second": bandwidth,
        },
        "launch_samples_nanoseconds": launch_durations,
        "provenance": {
            "kind": "measured_and_fitted", "device": str(device),
            "percentile": 25.0, "selection": "conservative_percentile",
            "local_dot_shapes_included": True,
        },
    }


def measure_single_group(args):
    import jax
    import numpy as np
    sizes = payload_sizes_bytes(args)
    kinds = tuple(item.strip() for item in args.collectives.split(","))
    devices = [device for device in jax.devices() if device.platform == "gpu"]
    axis_index_groups = None
    if args.axis_index_groups:
        axis_index_groups = [
            [int(value) for value in group.split(",")]
            for group in args.axis_index_groups.split(";")
        ]
        flattened = sorted(value for group in axis_index_groups for value in group)
        if flattened != list(range(len(devices))):
            raise SystemExit(
                "--axis-index-groups must partition every visible device once"
            )
        if any(len(group) != args.single_group_extent
               for group in axis_index_groups):
            raise SystemExit("axis-index group extent mismatch")
    elif len(devices) != args.single_group_extent:
        raise SystemExit(
            f"single group needs {args.single_group_extent} GPUs, "
            f"found {len(devices)}"
        )
    place = jax.pmap(lambda value: value, devices=devices)
    collectives = {}
    for kind in kinds:
        collective = operation(
            jax, kind, args.single_group_extent, axis_index_groups
        )
        compiled = jax.pmap(
            collective,
            axis_name="collective_axis", devices=devices,
        )
        # Repeat every collective inside one executable.  This removes
        # Python/PJRT launch latency exactly as collectives embedded in a
        # compiled model do.  For shape-changing gather/scatter operations the
        # original-shaped input is retained and one output element is threaded
        # into the next input.  That creates a real dependency without charging
        # a full payload copy or reduction to the collective model.
        in_graph_batch = True
        if in_graph_batch:
            def repeated(value):
                # Keep this unrolled.  Older CUDA/NCCL PJRT releases can
                # segfault when a collective is nested in an HLO while, while
                # real partitioned workloads contain the same sequence as
                # distinct static collective instructions.
                if kind not in ("all_gather", "reduce_scatter"):
                    state = value
                    for _ in range(args.timing_batch):
                        state = collective(state)
                    return state
                state = value
                gathered = collective(state)
                for _ in range(1, args.timing_batch):
                    # Preserve the original local shape while carrying a real
                    # dependency from one collective to the next.  Updating one
                    # element is deliberately tiny compared with copying or
                    # reducing the payload and prevents loop-invariant
                    # collective hoisting.
                    state = state.at[0].set(gathered[0])
                    gathered = collective(state)
                return gathered
            compiled_batch = jax.pmap(
                repeated, axis_name="collective_axis", devices=devices,
            )
        samples = []
        for size_bytes in sizes:
            elements = max(
                1, size_bytes // np.dtype(np.float32).itemsize
            )
            if kind in ("reduce_scatter", "all_to_all"):
                extent = args.single_group_extent
                elements = max(extent, elements // extent * extent)
            value = place(np.ones((len(devices), elements), dtype=np.float32))
            jax.block_until_ready(value)
            for _ in range(args.warmups):
                jax.block_until_ready(
                    compiled_batch(value) if in_graph_batch else compiled(value)
                )
            durations = []
            for _ in range(args.iterations):
                started = time.perf_counter_ns()
                if in_graph_batch:
                    result = compiled_batch(value)
                else:
                    result = None
                    for _ in range(args.timing_batch):
                        result = compiled(value)
                jax.block_until_ready(result)
                durations.append(
                    (time.perf_counter_ns() - started) / args.timing_batch
                )
            samples.append({
                "bytes": elements * 4,
                "durations_nanoseconds": durations,
                "median_nanoseconds": statistics.median(durations),
                "timing_batch": args.timing_batch,
                "timing_protocol": (
                    "single_executable_unrolled_dependent_collectives"
                    if in_graph_batch else
                    "asynchronous_batch_submission_then_single_synchronization"
                ),
            })
        factor = byte_factor(kind, args.single_group_extent)
        alpha, beta, r_squared = fit(samples, factor)
        collectives[kind] = {
            "formula_byte_factor": factor,
            "alpha_nanoseconds": alpha,
            "beta_nanoseconds_per_byte": beta,
            "r_squared": r_squared,
            "samples": samples,
        }
    args.single_group_output.write_text(json.dumps({
        "devices": [str(device) for device in devices],
        "axis_index_groups": axis_index_groups,
        "collectives": collectives,
    }, indent=2, sort_keys=True) + "\n")


def measure_group(args, tokens, groups):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
        output = Path(handle.name)
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--sizes-mib", args.sizes_mib,
        "--sizes-kib", args.sizes_kib,
        "--warmups", str(args.warmups),
        "--iterations", str(args.iterations),
        "--timing-batch", str(args.timing_batch),
        "--collectives", args.collectives,
        "--single-group-extent", str(len(groups[0])),
        "--axis-index-groups", ";".join(
            ",".join(str(value) for value in group) for group in groups
        ),
        "--single-group-output", str(output),
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(tokens)
    try:
        subprocess.run(command, check=True, env=environment)
        return json.loads(output.read_text())
    finally:
        output.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-shape", default="1,2,4")
    parser.add_argument("--mesh-axis-names", default="data,seq,model")
    parser.add_argument("--sizes-kib", default="4,16,64,256")
    parser.add_argument("--sizes-mib", default="1,4,16,64,128")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--timing-batch", type=int, default=16)
    parser.add_argument("--collectives", default=",".join(KINDS))
    parser.add_argument("--kernel-iterations", type=int, default=20)
    parser.add_argument("--skip-kernel", action="store_true")
    parser.add_argument(
        "--kernel-from", type=Path,
        help="preserve the kernel section from an existing calibration",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--single-group-extent", type=int)
    parser.add_argument("--single-group-output", type=Path)
    parser.add_argument("--axis-index-groups")
    args = parser.parse_args()
    if args.single_group_output is not None:
        if not args.single_group_extent:
            raise SystemExit("--single-group-output requires --single-group-extent")
        measure_single_group(args)
        return
    if args.output is None:
        raise SystemExit("--output is required")

    shape = positive_ints(args.mesh_shape, "--mesh-shape")
    names = tuple(item.strip() for item in args.mesh_axis_names.split(","))
    sizes = payload_sizes_bytes(args)
    kinds = tuple(item.strip() for item in args.collectives.split(","))
    if len(names) != len(shape) or any(not item for item in names):
        raise SystemExit("axis names must match mesh rank")
    if any(kind not in KINDS for kind in kinds):
        raise SystemExit(f"collectives must be in {KINDS}")
    if (args.warmups < 0 or args.iterations <= 0 or
            args.kernel_iterations <= 0 or args.timing_batch <= 0):
        raise SystemExit("invalid iteration counts")

    requested_devices = math.prod(shape)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = ([item.strip() for item in visible.split(",") if item.strip()]
              if visible else [str(index) for index in range(requested_devices)])
    if len(tokens) < requested_devices:
        raise SystemExit(
            f"mesh needs {requested_devices} visible GPUs, found {len(tokens)}"
        )
    tokens = tokens[:requested_devices]

    import jax
    devices = [device for device in jax.devices() if device.platform == "gpu"]
    if len(devices) < requested_devices:
        raise SystemExit(
            f"mesh needs {requested_devices} GPUs, found {len(devices)}"
        )
    devices = devices[:requested_devices]
    if args.kernel_from is not None:
        source = json.loads(args.kernel_from.read_text())
        kernel = source.get("kernel")
        if not isinstance(kernel, dict):
            raise SystemExit(f"kernel section is missing in {args.kernel_from}")
    else:
        kernel = (
            None if args.skip_kernel
            else measure_kernel_model(jax, devices[0], args.kernel_iterations)
        )

    axes, alphas, betas = [], [], []
    collective_alpha = {kind: [] for kind in kinds}
    collective_beta = {kind: [] for kind in kinds}
    logical_ids = list(range(requested_devices))
    for axis, (name, extent) in enumerate(zip(names, shape, strict=True)):
        groups = []
        token_groups = axis_groups(tokens, shape, axis)
        id_groups = axis_groups(logical_ids, shape, axis)
        measured = (measure_group(args, tokens, id_groups)
                    if extent > 1 else None)
        for group_index, (group_tokens, group_ids) in enumerate(
            zip(token_groups, id_groups, strict=True)
        ):
            groups.append({
                "group_index": group_index,
                "device_ids": group_ids,
                "cuda_visible_devices": group_tokens,
                "devices": (
                    [measured["devices"][index] for index in group_ids]
                    if measured is not None else
                    [str(devices[group_ids[0]])]
                ),
                "collectives": (
                    measured["collectives"] if measured is not None else {}
                ),
            })
        envelopes = {}
        payload = max(sizes)
        for kind in kinds:
            fits = [group["collectives"].get(kind) for group in groups]
            fits = [value for value in fits if value]
            if fits:
                factor = byte_factor(kind, extent)
                worst = max(
                    fits,
                    key=lambda value: value["alpha_nanoseconds"]
                    + value["beta_nanoseconds_per_byte"] * factor * payload,
                )
                kind_alpha = worst["alpha_nanoseconds"]
                kind_beta = worst["beta_nanoseconds_per_byte"]
            else:
                kind_alpha = kind_beta = 0.0
            collective_alpha[kind].append(kind_alpha)
            collective_beta[kind].append(kind_beta)
            envelopes[kind] = {
                "source": "concurrent_axis_groups_critical_path",
                "alpha_nanoseconds": kind_alpha,
                "beta_nanoseconds_per_byte": kind_beta,
            }
        alphas.append(collective_alpha.get("all_reduce", [0.0])[-1])
        betas.append(collective_beta.get("all_reduce", [0.0])[-1])
        axes.append({
            "name": name, "size": extent, "groups": groups,
            "xla_collective_envelopes": envelopes,
        })

    result = {
        "schema": SCHEMA, "schema_version": SCHEMA_VERSION,
        "created_unix_seconds": time.time(),
        "provenance": {
            "kind": "measured", "host": platform.node(),
            "jax_version": jax.__version__,
            "jaxlib_version": getattr(jax.lib, "__version__", None),
            "devices": [str(device) for device in devices],
            "cuda_visible_devices": tokens,
            "nvidia_smi_topology": topology(),
            "kernel_source": (
                str(args.kernel_from) if args.kernel_from is not None else None
            ),
        },
        "mesh_shape": list(shape), "mesh_axis_names": list(names),
        "cost_unit": "nanoseconds", "warmups": args.warmups,
        "iterations": args.iterations, "timing_batch": args.timing_batch,
        "timing_protocol": (
            "single_executable_unrolled_dependent_collectives_"
            "concurrent_axis_groups"
        ),
        "payload_sizes_bytes": list(sizes), "axes": axes,
        "collective_alpha": collective_alpha,
        "collective_beta": collective_beta,
        "xla_mesh_alpha": alphas, "xla_mesh_beta": betas,
        "mesh_alpha_env": ":".join(f"{value:.17g}" for value in alphas),
        "mesh_beta_env": ":".join(f"{value:.17g}" for value in betas),
        "kernel": kernel,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

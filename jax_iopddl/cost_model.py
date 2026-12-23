#!/usr/bin/env python3
"""Calibrated runtime-model helpers with explicit units and provenance."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import statistics
from pathlib import Path
from typing import Iterable


CALIBRATION_SCHEMA = "jax-shardy-device-calibration"
CALIBRATION_VERSION = 3
SUPPORTED_CALIBRATION_VERSIONS = frozenset((2, 3))
MODEL_SCHEMA = "jax-shardy-cost-model"
MODEL_VERSION = 7


def kernel_launch_nanoseconds(kernel: dict) -> float:
    """Prefer a calibrated device interval over synchronized host dispatch."""
    return float(kernel.get("device_kernel_launch_nanoseconds", kernel["launch_nanoseconds"]))


@dataclass(frozen=True)
class Roofline:
    flop_per_second: float
    memory_bytes_per_second: float
    launch_nanoseconds: float = 0.0

    def estimate_nanoseconds(self, flops: float, bytes_moved: float) -> float:
        if self.flop_per_second <= 0 or self.memory_bytes_per_second <= 0:
            raise ValueError("roofline rates must be positive")
        return self.launch_nanoseconds + 1e9 * max(
            flops / self.flop_per_second,
            bytes_moved / self.memory_bytes_per_second,
        )


@dataclass(frozen=True)
class GemmSample:
    m: int
    n: int
    k: int
    dtype: str
    lhs_contracting_last: bool
    rhs_contracting_last: bool
    flop_per_second: float


@dataclass(frozen=True)
class ConvSample:
    batch: int
    spatial: int
    input_channels: int
    output_channels: int
    kernel_spatial: int
    flop_per_second: float
    kind: str = "forward"
    workspace_bytes: int | None = None


def gemm_samples(
    calibration: dict, *, dtype: str = "bfloat16"
) -> tuple[GemmSample, ...]:
    """Return validated GEMM samples for one arithmetic dtype."""
    result = []
    for value in calibration.get("kernel", {}).get("gemm_samples", []):
        if value.get("dtype") != dtype:
            continue
        sample = GemmSample(
            m=int(value["m"]),
            n=int(value["n"]),
            k=int(value["k"]),
            dtype=dtype,
            lhs_contracting_last=bool(value.get("lhs_contracting_last", True)),
            rhs_contracting_last=bool(value.get("rhs_contracting_last", False)),
            flop_per_second=float(value["effective_flop_per_second"]),
        )
        if min(sample.m, sample.n, sample.k) <= 0:
            raise ValueError("GEMM dimensions must be positive")
        if not math.isfinite(sample.flop_per_second) or sample.flop_per_second <= 0:
            raise ValueError("GEMM throughput must be positive and finite")
        result.append(sample)
    return tuple(result)


def conv_samples(
    calibration: dict, *, table: str = "conv_samples",
    dtype: str = "bfloat16",
) -> tuple[ConvSample, ...]:
    """Return validated convolution measurements from one calibration table."""
    result = []
    for value in calibration.get("kernel", {}).get(table, []):
        if value.get("dtype") != dtype:
            continue
        sample = ConvSample(
            batch=int(value["batch"]),
            spatial=int(value["spatial"]),
            input_channels=int(value["input_channels"]),
            output_channels=int(value["output_channels"]),
            kernel_spatial=int(value["kernel_spatial"]),
            flop_per_second=float(value["effective_flop_per_second"]),
            kind=str(value.get("kind", "forward")),
            workspace_bytes=(
                int(value["workspace_bytes"])
                if "workspace_bytes" in value
                else None
            ),
        )
        if min(
            sample.batch,
            sample.spatial,
            sample.input_channels,
            sample.output_channels,
            sample.kernel_spatial,
        ) <= 0:
            raise ValueError("convolution coordinates must be positive")
        if not math.isfinite(sample.flop_per_second) or sample.flop_per_second <= 0:
            raise ValueError("convolution throughput must be positive and finite")
        if sample.kind not in ("forward", "backward_input", "backward_filter"):
            raise ValueError(f"unknown convolution kind {sample.kind}")
        if sample.workspace_bytes is not None and sample.workspace_bytes < 0:
            raise ValueError("convolution workspace must be nonnegative")
        result.append(sample)
    return tuple(result)


def conv_throughput_samples(calibration: dict) -> tuple[ConvSample, ...]:
    """Return samples for the convolution dtype actually emitted by XLA.

    On V100 the BF16 U-Net operands are promoted to F32 before cuDNN.  Pricing
    those calls with logical BF16/NHWC probes can reverse the optimizer's
    ranking for highly asymmetric channel shardings.  A hardware profile may
    therefore provide ``postcompiled_conv_samples`` measured from the emitted
    F32/NCHW calls.  Use it whenever the calibrated backend element width says
    that the promotion is active, while retaining the logical BF16 table as a
    portable fallback.
    """
    kernel = calibration.get("kernel", {})
    if int(kernel.get("bf16_backend_bytes_per_element", 2)) > 2:
        promoted = conv_samples(
            calibration, table="postcompiled_conv_samples", dtype="float32"
        )
        if promoted:
            return promoted
    return conv_samples(calibration)


def conv_workspace_samples(calibration: dict) -> tuple[ConvSample, ...]:
    """Return workspace samples without replacing the throughput table.

    Older calibrations may keep ``workspace_bytes`` beside ``conv_samples``.
    New profiles use a separate table because workspace profiling must not
    silently alter the optimizer's validated convolution-time objective.
    """
    values = calibration.get("kernel", {}).get("conv_workspace_samples")
    if values is None:
        return tuple(
            sample for sample in conv_samples(calibration)
            if sample.workspace_bytes is not None
        )
    return conv_samples({"kernel": {"conv_samples": values}})


def conv_throughput(
    batch: int,
    spatial: int,
    input_channels: int,
    output_channels: int,
    kernel_spatial: int,
    samples: Iterable[ConvSample],
    *,
    kind: str = "forward",
    model: str = "nearest_log_conv",
    neighbors: int = 4,
) -> float:
    """Estimate convolution throughput in log shape-coordinate space."""
    query = (batch, spatial, input_channels, output_channels, kernel_spatial)
    if min(query) <= 0:
        raise ValueError("convolution coordinates must be positive")
    if kind not in ("forward", "backward_input", "backward_filter"):
        raise ValueError(f"unknown convolution kind {kind}")
    points = tuple(sample for sample in samples if sample.kind == kind)
    if not points:
        raise ValueError(f"convolution throughput model requires {kind} samples")
    distances = sorted(
        (
            math.sqrt(
                sum(
                    math.log2(actual / measured) ** 2
                    for actual, measured in zip(
                        query,
                        (
                            sample.batch,
                            sample.spatial,
                            sample.input_channels,
                            sample.output_channels,
                            sample.kernel_spatial,
                        ),
                        strict=True,
                    )
                )
            ),
            sample.flop_per_second,
        )
        for sample in points
    )
    if model == "nearest_log_conv":
        return distances[0][1]
    if model != "idw_log_conv":
        raise ValueError(f"unknown convolution throughput model {model}")
    if distances[0][0] < 1e-12:
        return distances[0][1]
    selected = distances[: max(1, min(neighbors, len(distances)))]
    weights = [1.0 / distance**2 for distance, _ in selected]
    return math.exp(
        sum(weight * math.log(rate) for weight, (_, rate) in zip(weights, selected))
        / sum(weights)
    )


def conv_leave_one_out_metrics(
    samples: Iterable[ConvSample], *, model: str
) -> dict[str, float | int] | None:
    points = tuple(samples)
    if len(points) < 2:
        return None
    factor_errors = []
    for index, sample in enumerate(points):
        training = points[:index] + points[index + 1 :]
        training = tuple(point for point in training if point.kind == sample.kind)
        if not training:
            continue
        predicted = conv_throughput(
            sample.batch,
            sample.spatial,
            sample.input_channels,
            sample.output_channels,
            sample.kernel_spatial,
            training,
            kind=sample.kind,
            model=model,
        )
        factor_errors.append(
            math.exp(abs(math.log(predicted / sample.flop_per_second)))
        )
    if not factor_errors:
        return None
    return {
        "sample_count": len(points),
        "median_factor_error": statistics.median(factor_errors),
        "geometric_mean_factor_error": math.exp(
            statistics.fmean(math.log(value) for value in factor_errors)
        ),
        "max_factor_error": max(factor_errors),
    }


def mnk_throughput(
    m: int,
    n: int,
    k: int,
    samples: Iterable[GemmSample],
    *,
    model: str = "nearest_log_mnk",
    neighbors: int = 4,
    lhs_contracting_last: bool | None = None,
    rhs_contracting_last: bool | None = None,
) -> float:
    """Estimate GEMM throughput using distance in log2(M,N,K) space."""
    if min(m, n, k) <= 0:
        raise ValueError("GEMM dimensions must be positive")
    points = tuple(
        sample
        for sample in samples
        if (
            lhs_contracting_last is None
            or sample.lhs_contracting_last == lhs_contracting_last
        )
        and (
            rhs_contracting_last is None
            or sample.rhs_contracting_last == rhs_contracting_last
        )
    )
    if not points:
        raise ValueError("MNK throughput model requires GEMM samples")
    distances = sorted(
        (
            math.sqrt(
                (math.log2(m / sample.m)) ** 2
                + (math.log2(n / sample.n)) ** 2
                + (math.log2(k / sample.k)) ** 2
            ),
            sample.flop_per_second,
        )
        for sample in points
    )
    if model == "nearest_log_mnk":
        return distances[0][1]
    if model != "idw_log_mnk":
        raise ValueError(f"unknown dot throughput model {model}")
    if distances[0][0] < 1e-12:
        return distances[0][1]
    selected = distances[: max(1, min(neighbors, len(distances)))]
    weights = [1.0 / distance**2 for distance, _ in selected]
    # Interpolate the logarithm so throughput remains positive and no single
    # high-throughput sample dominates merely because rates are linear.
    return math.exp(
        sum(weight * math.log(rate) for weight, (_, rate) in zip(weights, selected))
        / sum(weights)
    )


def mnk_leave_one_out_metrics(
    samples: Iterable[GemmSample], *, model: str
) -> dict[str, float | int] | None:
    """Measure multiplicative MNK prediction error without self-matches."""
    points = tuple(samples)
    if len(points) < 2:
        return None
    factor_errors = []
    for index, sample in enumerate(points):
        training = points[:index] + points[index + 1 :]
        if not any(
            candidate.lhs_contracting_last == sample.lhs_contracting_last
            and candidate.rhs_contracting_last == sample.rhs_contracting_last
            for candidate in training
        ):
            continue
        predicted = mnk_throughput(
            sample.m,
            sample.n,
            sample.k,
            training,
            model=model,
            lhs_contracting_last=sample.lhs_contracting_last,
            rhs_contracting_last=sample.rhs_contracting_last,
        )
        factor_errors.append(
            math.exp(abs(math.log(predicted / sample.flop_per_second)))
        )
    if not factor_errors:
        return None
    return {
        "sample_count": len(factor_errors),
        "median_factor_error": statistics.median(factor_errors),
        "geometric_mean_factor_error": math.exp(
            statistics.fmean(math.log(value) for value in factor_errors)
        ),
        "max_factor_error": max(factor_errors),
    }


def local_dimension_ratio(extent: int, tiles: int) -> float:
    if extent <= 0 or tiles <= 0:
        raise ValueError("dimension extent and tile count must be positive")
    return math.ceil(extent / tiles) / extent


def local_dot_flops(
    global_flops: float,
    output_shape: Iterable[int],
    output_tiles: Iterable[int],
    lhs_shape: Iterable[int],
    lhs_tiles: Iterable[int],
    lhs_contracting_dimensions: Iterable[int],
) -> float:
    """Mirror the XLA local-dot work calculation used by model version 2."""
    output_shape = tuple(output_shape)
    output_tiles = tuple(output_tiles)
    lhs_shape = tuple(lhs_shape)
    lhs_tiles = tuple(lhs_tiles)
    if len(output_shape) != len(output_tiles) or len(lhs_shape) != len(lhs_tiles):
        raise ValueError("shape and tile ranks differ")
    ratio = math.prod(
        local_dimension_ratio(extent, tiles)
        for extent, tiles in zip(output_shape, output_tiles, strict=True)
    )
    ratio *= math.prod(
        local_dimension_ratio(lhs_shape[dimension], lhs_tiles[dimension])
        for dimension in lhs_contracting_dimensions
    )
    return global_flops * ratio


def overlapped_nanoseconds(
    compute: float, communication: float, fraction: float
) -> float:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("overlap fraction must be in [0,1]")
    return compute + communication - fraction * min(compute, communication)


def materialization_bytes(
    full_operand_bytes: Iterable[int],
    local_operand_bytes: Iterable[int],
    safety_factor: float = 1.0,
) -> int:
    """Conservative peak extra storage for a full-materialization fallback."""
    if safety_factor < 1.0:
        raise ValueError("materialization safety factor must be >= 1")
    extras = [
        max(0, full - local)
        for full, local in zip(
            full_operand_bytes, local_operand_bytes, strict=True
        )
    ]
    return math.ceil(max(extras, default=0) * safety_factor)


def load_calibration(path: Path) -> dict:
    value = json.loads(path.read_text())
    if (
        value.get("schema") != CALIBRATION_SCHEMA
        or value.get("schema_version") not in SUPPORTED_CALIBRATION_VERSIONS
    ):
        raise ValueError(f"unsupported calibration schema in {path}")
    if value.get("cost_unit") != "nanoseconds":
        raise ValueError("calibration cost unit must be nanoseconds")
    shape = value.get("mesh_shape")
    alpha = value.get("xla_mesh_alpha")
    beta = value.get("xla_mesh_beta")
    if (
        not isinstance(shape, list)
        or len(alpha or []) != len(shape)
        or len(beta or []) != len(shape)
    ):
        raise ValueError("calibration mesh vectors do not match mesh shape")
    for name, values in (("alpha", alpha), ("beta", beta)):
        if any(
            not isinstance(item, (int, float))
            or not math.isfinite(item)
            or item < 0
            for item in values
        ):
            raise ValueError(f"invalid {name} calibration")
    return value


def compiler_environment(
    calibration: dict,
    *,
    mode: str,
    overlap_fraction: float = 0.0,
    materialization_safety_factor: float = 1.1,
    fusion_intermediate_memory_scale: float = 0.0,
    rematerializable_memory_scale: float = 0.0,
    local_dot_work: str = "exact_dimensions",
    dot_throughput_model: str = "scalar",
    conv_throughput_model: str = "scalar",
    conv_halo_cost_scale: float = 1.0,
    all_to_all_alpha_scale: float = 1.0,
    collective_axis_scales: Iterable[float] | None = None,
) -> dict[str, str]:
    if mode == "legacy":
        return {"XLA_AUTO_SHARDING_COST_MODEL": "legacy"}
    if mode != "calibrated":
        raise ValueError(f"unknown cost model {mode}")
    if not 0.0 <= overlap_fraction <= 1.0:
        raise ValueError("overlap fraction must be in [0,1]")
    if materialization_safety_factor < 1.0:
        raise ValueError("materialization safety factor must be >= 1")
    if not 0.0 <= fusion_intermediate_memory_scale <= 1.0:
        raise ValueError("fusion intermediate memory scale must be in [0,1]")
    if not 0.0 <= rematerializable_memory_scale <= 1.0:
        raise ValueError("rematerializable memory scale must be in [0,1]")
    if not math.isfinite(all_to_all_alpha_scale) or all_to_all_alpha_scale <= 0:
        raise ValueError("all-to-all alpha scale must be finite and positive")
    axis_scales = tuple(
        1.0 for _ in calibration.get("mesh_shape", [])
    ) if collective_axis_scales is None else tuple(collective_axis_scales)
    if len(axis_scales) != len(calibration.get("mesh_shape", [])):
        raise ValueError("collective axis scales must match calibration mesh rank")
    if any(not math.isfinite(value) or value <= 0 for value in axis_scales):
        raise ValueError("collective axis scales must be finite and positive")
    if local_dot_work not in ("exact_dimensions", "legacy_sqrt_tiles"):
        raise ValueError("unknown local dot-work model")
    if dot_throughput_model not in (
        "scalar",
        "nearest_log_mnk",
        "idw_log_mnk",
    ):
        raise ValueError("unknown dot throughput model")
    if conv_throughput_model not in (
        "scalar",
        "nearest_log_conv",
        "idw_log_conv",
    ):
        raise ValueError("unknown convolution throughput model")
    if not math.isfinite(conv_halo_cost_scale) or conv_halo_cost_scale < 0:
        raise ValueError("convolution halo cost scale must be finite and nonnegative")
    kernel = calibration.get("kernel", {})
    required = (
        "flop_per_second",
        "memory_bytes_per_second",
        "launch_nanoseconds",
    )
    if any(key not in kernel for key in required):
        raise ValueError("calibration has no kernel roofline measurements")
    samples = gemm_samples(calibration)
    f16_samples = gemm_samples(calibration, dtype="float16")
    f32_samples = gemm_samples(calibration, dtype="float32")
    int8_samples = gemm_samples(calibration, dtype="int8")
    convolutions = conv_throughput_samples(calibration)
    convolution_workspaces = conv_workspace_samples(calibration)
    if dot_throughput_model != "scalar" and not (samples or f16_samples or f32_samples or int8_samples):
        raise ValueError("MNK dot throughput model requires GEMM samples")
    if conv_throughput_model != "scalar" and not convolutions:
        raise ValueError("convolution throughput model requires samples")
    environment = {
        "XLA_AUTO_SHARDING_COST_MODEL": "calibrated",
        "XLA_AUTO_SHARDING_MESH_ALPHA": ":".join(
            str(item) for item in calibration["xla_mesh_alpha"]
        ),
        "XLA_AUTO_SHARDING_MESH_BETA": ":".join(
            str(item) for item in calibration["xla_mesh_beta"]
        ),
        "XLA_AUTO_SHARDING_DEVICE_FLOPS_PER_SECOND": str(
            kernel["flop_per_second"]
        ),
        "XLA_AUTO_SHARDING_F16_FLOPS_PER_SECOND": str(
            kernel.get(
                "f16_flop_per_second",
                statistics.median(
                    sample.flop_per_second for sample in f16_samples
                )
                if f16_samples
                else kernel["flop_per_second"],
            )
        ),
        "XLA_AUTO_SHARDING_F32_FLOPS_PER_SECOND": str(
            kernel.get(
                "f32_flop_per_second",
                statistics.median(
                    sample.flop_per_second for sample in f32_samples
                )
                if f32_samples
                else kernel["flop_per_second"],
            )
        ),
        "XLA_AUTO_SHARDING_BF16_BACKEND_BYTES_PER_ELEMENT": str(
            int(kernel.get("bf16_backend_bytes_per_element", 2))
        ),
        "XLA_AUTO_SHARDING_MEMORY_BANDWIDTH_BYTES_PER_SECOND": str(
            kernel["memory_bytes_per_second"]
        ),
        "XLA_AUTO_SHARDING_KERNEL_LAUNCH_NANOSECONDS": str(
            kernel_launch_nanoseconds(kernel)
        ),
        "XLA_AUTO_SHARDING_OVERLAP_FRACTION": str(overlap_fraction),
        "XLA_AUTO_SHARDING_MATERIALIZATION_SAFETY_FACTOR": str(
            materialization_safety_factor
        ),
        "XLA_AUTO_SHARDING_FUSION_INTERMEDIATE_MEMORY_SCALE": str(
            fusion_intermediate_memory_scale
        ),
        "XLA_AUTO_SHARDING_REMATERIALIZABLE_MEMORY_SCALE": str(
            rematerializable_memory_scale
        ),
        "XLA_AUTO_SHARDING_REMATERIALIZATION_COST_NS_PER_BYTE": str(
            materialization_safety_factor
            * 1.0e9
            / float(kernel["memory_bytes_per_second"])
        ),
        "XLA_AUTO_SHARDING_FALLBACK_MATERIALIZATION_COST_NS_PER_BYTE": str(
            materialization_safety_factor
            * 1.0e9
            / float(kernel["memory_bytes_per_second"])
        ),
        "XLA_AUTO_SHARDING_LOCAL_DOT_WORK_MODEL": local_dot_work,
        "XLA_AUTO_SHARDING_DOT_THROUGHPUT_MODEL": dot_throughput_model,
        "XLA_AUTO_SHARDING_CONV_THROUGHPUT_MODEL": conv_throughput_model,
        "XLA_AUTO_SHARDING_CONV_HALO_COST_SCALE": str(conv_halo_cost_scale),
        **{
            f"XLA_AUTO_SHARDING_{kind.upper()}_{component.upper()}": ":".join(
                str(
                    item
                    * axis_scales[index]
                    * (
                        all_to_all_alpha_scale
                        if kind == "all_to_all" and component == "alpha"
                        else 1.0
                    )
                )
                for index, item in enumerate(
                    calibration[f"collective_{component}"][kind]
                )
            )
            for kind in (
                "all_reduce",
                "all_gather",
                "reduce_scatter",
                "all_to_all",
            )
            for component in ("alpha", "beta")
            if kind in calibration.get(f"collective_{component}", {})
        },
    }
    # A recurrent graph can contain only shardings that combine every logical
    # mesh axis on one tensor dimension.  Shardy then canonicalizes the 2-D
    # mesh to one physical axis of size product(mesh_shape).  Preserve the
    # measured full-mesh collective cost for that representation instead of
    # rejecting the otherwise valid optimizer problem or guessing from one
    # logical axis.
    flattened_size = math.prod(calibration.get("mesh_shape", []))
    for axis in calibration.get("postcompiled_collective_axes", []):
        if axis.get("size") != flattened_size:
            continue
        envelopes = axis.get("xla_collective_envelopes", {})
        envelope = envelopes.get("all_reduce")
        if not isinstance(envelope, dict):
            continue
        alpha = envelope.get("alpha_nanoseconds")
        beta = envelope.get("beta_nanoseconds_per_byte")
        if all(
            isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= 0
            for value in (alpha, beta)
        ):
            environment["XLA_AUTO_SHARDING_FLAT_MESH_ALPHA"] = str(alpha)
            environment["XLA_AUTO_SHARDING_FLAT_MESH_BETA"] = str(beta)
            for kind, kind_envelope in envelopes.items():
                if not isinstance(kind_envelope, dict):
                    continue
                kind_alpha = kind_envelope.get("alpha_nanoseconds")
                kind_beta = kind_envelope.get("beta_nanoseconds_per_byte")
                if not all(
                    isinstance(value, (int, float))
                    and math.isfinite(value)
                    and value >= 0
                    for value in (kind_alpha, kind_beta)
                ):
                    continue
                prefix = f"XLA_AUTO_SHARDING_FLAT_{kind.upper()}"
                environment[f"{prefix}_ALPHA"] = str(kind_alpha)
                environment[f"{prefix}_BETA"] = str(kind_beta)
            break
    if samples:
        environment["XLA_AUTO_SHARDING_DOT_THROUGHPUT_TABLE"] = ";".join(
            f"{sample.m},{sample.n},{sample.k},"
            f"{1 if sample.lhs_contracting_last else 2},"
            f"{1 if sample.rhs_contracting_last else 2},"
            f"{sample.flop_per_second:.17g}"
            for sample in samples
        )
    if f16_samples:
        environment["XLA_AUTO_SHARDING_F16_DOT_THROUGHPUT_TABLE"] = ";".join(
            f"{sample.m},{sample.n},{sample.k},"
            f"{1 if sample.lhs_contracting_last else 2},"
            f"{1 if sample.rhs_contracting_last else 2},"
            f"{sample.flop_per_second:.17g}"
            for sample in f16_samples
        )
    if f32_samples:
        environment["XLA_AUTO_SHARDING_F32_DOT_THROUGHPUT_TABLE"] = ";".join(
            f"{sample.m},{sample.n},{sample.k},"
            f"{1 if sample.lhs_contracting_last else 2},"
            f"{1 if sample.rhs_contracting_last else 2},"
            f"{sample.flop_per_second:.17g}"
            for sample in f32_samples
        )
    if int8_samples:
        environment["XLA_AUTO_SHARDING_INT8_OPS_PER_SECOND"] = str(
            statistics.median(sample.flop_per_second for sample in int8_samples)
        )
        environment["XLA_AUTO_SHARDING_INT8_DOT_THROUGHPUT_TABLE"] = ";".join(
            f"{sample.m},{sample.n},{sample.k},"
            f"{1 if sample.lhs_contracting_last else 2},"
            f"{1 if sample.rhs_contracting_last else 2},"
            f"{sample.flop_per_second:.17g}"
            for sample in int8_samples
        )
    if convolutions:
        environment["XLA_AUTO_SHARDING_CONV_THROUGHPUT_TABLE"] = ";".join(
            f"{ {'forward': 1, 'backward_input': 2, 'backward_filter': 3}[sample.kind]},"
            f"{sample.batch},{sample.spatial},{sample.input_channels},"
            f"{sample.output_channels},{sample.kernel_spatial},"
            f"{sample.flop_per_second:.17g}"
            for sample in convolutions
        )
        if convolution_workspaces:
            environment["XLA_AUTO_SHARDING_CONV_WORKSPACE_TABLE"] = ";".join(
                f"{ {'forward': 1, 'backward_input': 2, 'backward_filter': 3}[sample.kind]},"
                f"{sample.batch},{sample.spatial},{sample.input_channels},"
                f"{sample.output_channels},{sample.kernel_spatial},"
                f"{sample.workspace_bytes}"
                for sample in convolution_workspaces
            )
    return environment


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + end - 1) / 2 + 1
        for item in order[index:end]:
            result[item] = rank
        index = end
    return result


def spearman(predicted: list[float], measured: list[float]) -> float | None:
    if len(predicted) != len(measured):
        raise ValueError("rank vectors differ")
    if len(predicted) < 2:
        return None
    x = ranks(predicted)
    y = ranks(measured)
    mean_x = statistics.fmean(x)
    mean_y = statistics.fmean(y)
    numerator = sum(
        (a - mean_x) * (b - mean_y) for a, b in zip(x, y, strict=True)
    )
    denominator = math.sqrt(
        sum((item - mean_x) ** 2 for item in x)
        * sum((item - mean_y) ** 2 for item in y)
    )
    return numerator / denominator if denominator else None


def model_provenance(
    calibration: dict | None, mode: str, components: dict
) -> dict:
    return {
        "schema": MODEL_SCHEMA,
        "schema_version": MODEL_VERSION,
        "mode": mode,
        "components": components,
        "calibration": None
        if calibration is None
        else {
            "schema": calibration["schema"],
            "schema_version": calibration["schema_version"],
            "created_unix_seconds": calibration.get("created_unix_seconds"),
            "provenance": calibration.get("provenance"),
        },
    }

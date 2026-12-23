#!/usr/bin/env python3
"""Summarize cuBLAS matmul shapes and GEMM-calibration coverage from HLO text."""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
from pathlib import Path


NAME = r"%[A-Za-z0-9_.-]+"
OPERAND_NAME = rf"{NAME}(?:#\d+)?"
SHAPE = re.compile(
    rf"^\s*(?:ROOT\s+)?(?P<name>{NAME})\s*=\s*"
    r"(?P<shape>[A-Za-z0-9_]+\[[0-9,]*\](?:\{[^}]*\})?)\s+"
)
ARRAY = re.compile(r"^(?P<dtype>[A-Za-z0-9_]+)\[(?P<dims>[0-9,]*)\]")
ARRAY_SHAPE = re.compile(
    r"[A-Za-z0-9_]+\[[0-9,]*\](?:\{[^}]*\})?"
)
CUSTOM_CALL = re.compile(r"custom-call\((?P<operands>[^)]*)\)")
DOT = re.compile(r"\bdot\((?P<operands>[^)]*)\)")


def array_dimensions(shape: str) -> tuple[int, ...]:
    match = ARRAY.match(shape)
    if not match:
        raise ValueError(f"not an array shape: {shape}")
    value = match.group("dims")
    return tuple(int(item) for item in value.split(",")) if value else ()


def array_dtype(shape: str) -> str:
    match = ARRAY.match(shape)
    if not match:
        raise ValueError(f"not an array shape: {shape}")
    return match.group("dtype")


def dimension_list(line: str, name: str) -> tuple[int, ...]:
    match = re.search(rf'"{re.escape(name)}":\[(?P<values>[^]]*)\]', line)
    if not match:
        short = name.replace("_dimensions", "_dims")
        match = re.search(rf"\b{re.escape(short)}=\{{(?P<values>[^}}]*)\}}", line)
    if not match:
        return ()
    return tuple(int(item) for item in re.findall(r"\d+", match.group("values")))


def product(values) -> int:
    return math.prod(values)


def local_mnk(
    lhs: tuple[int, ...], rhs: tuple[int, ...], line: str
) -> tuple[int, int, int, bool, bool]:
    lhs_contract = dimension_list(line, "lhs_contracting_dimensions")
    rhs_contract = dimension_list(line, "rhs_contracting_dimensions")
    lhs_batch = dimension_list(line, "lhs_batch_dimensions")
    rhs_batch = dimension_list(line, "rhs_batch_dimensions")
    if not lhs_contract or not rhs_contract:
        raise ValueError("matmul has no contracting dimensions")
    batch = product(lhs[index] for index in lhs_batch)
    m = product(
        extent
        for index, extent in enumerate(lhs)
        if index not in lhs_contract and index not in lhs_batch
    )
    n = product(
        extent
        for index, extent in enumerate(rhs)
        if index not in rhs_contract and index not in rhs_batch
    )
    k = product(lhs[index] for index in lhs_contract)
    rhs_k = product(rhs[index] for index in rhs_contract)
    if k != rhs_k:
        raise ValueError(f"contracting extents differ: {k} != {rhs_k}")
    lhs_contracting_last = tuple(lhs_contract) == tuple(
        range(len(lhs) - len(lhs_contract), len(lhs))
    )
    rhs_contracting_last = tuple(rhs_contract) == tuple(
        range(len(rhs) - len(rhs_contract), len(rhs))
    )
    return batch * m, n, k, lhs_contracting_last, rhs_contracting_last


def extract(
    path: Path, line_multipliers: dict[int, int] | None = None, *, include_fused_dots: bool = False,
) -> tuple[collections.Counter, list[str]]:
    shapes: dict[str, str] = {}
    rows: collections.Counter[tuple[int, int, int, bool, bool]] = (
        collections.Counter()
    )
    skipped: list[str] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        shape_match = SHAPE.match(line)
        if shape_match:
            shapes[shape_match.group("name")] = shape_match.group("shape")
        else:
            # Optimized HLO uses ``%tuple#N`` operands without materializing
            # get-tuple-element instructions.  Preserve each component shape
            # so GEMMs fed directly from loop/entry tuples are not dropped.
            definition = re.match(
                rf"^\s*(?:ROOT\s+)?(?P<name>{NAME})\s*=\s*(?P<right>.*)",
                line,
            )
            if definition:
                operation = re.search(
                    r"\s[A-Za-z][A-Za-z0-9_-]*\(",
                    definition.group("right"),
                )
                result = (
                    definition.group("right")[:operation.start()]
                    if operation else ""
                )
                elements = ARRAY_SHAPE.findall(result)
                for index, shape in enumerate(elements):
                    shapes[f"{definition.group('name')}#{index}"] = shape
        multiplier = line_multipliers.get(line_number, 0) if line_multipliers is not None else 1
        if not multiplier:
            continue
        if 'custom_call_target="__cublas$lt$matmul"' in line:
            call = CUSTOM_CALL.search(line)
        elif include_fused_dots and shape_match:
            call = DOT.search(line)
        else:
            continue
        if not call:
            continue
        operands = re.findall(OPERAND_NAME, call.group("operands")) if call else []
        try:
            if len(operands) < 2:
                raise ValueError("fewer than two operands")
            dtype = array_dtype(shapes[operands[0]])
            lhs = array_dimensions(shapes[operands[0]])
            rhs = array_dimensions(shapes[operands[1]])
            rows[(dtype,) + local_mnk(lhs, rhs, line)] += multiplier
        except (KeyError, ValueError) as error:
            skipped.append(f"line {line_number}: {error}")
    return rows, skipped


def calibration_samples(path: Path | None) -> list[dict]:
    if path is None:
        return []
    document = json.loads(path.read_text())
    return document.get("kernel", {}).get("gemm_samples", [])


def coverage(dtype, mnk, lhs_last, rhs_last, samples) -> dict | None:
    aliases = {"f16": "float16", "bf16": "bfloat16", "f32": "float32", "s8": "int8"}
    candidates = [
        row for row in samples
        if row.get("dtype") == aliases.get(dtype, dtype)
        and bool(row.get("lhs_contracting_last")) == lhs_last
        and bool(row.get("rhs_contracting_last")) == rhs_last
    ]
    if not candidates:
        return None
    distances = sorted((
        (
            math.sqrt(sum(
                math.log2(value / float(row[name])) ** 2
                for value, name in zip(mnk, ("m", "n", "k"), strict=True)
            )),
            row,
        )
        for row in candidates
    ), key=lambda item: item[0])
    if distances[0][0] < 1e-12:
        throughput = float(distances[0][1]["effective_flop_per_second"])
    else:
        neighbors = distances[:4]
        weights = [1.0 / distance**2 for distance, _ in neighbors]
        throughput = math.exp(
            sum(weight * math.log(float(row["effective_flop_per_second"]))
                for weight, (_, row) in zip(weights, neighbors, strict=True))
            / sum(weights)
        )
    nearest = distances[0]
    return {
        "nearest_log2_distance": nearest[0],
        "nearest_sample_mnk": [
            int(nearest[1][name]) for name in ("m", "n", "k")
        ],
        "idw_flop_per_second": throughput,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("hlo", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-fused-dots", action="store_true")
    args = parser.parse_args()

    rows, skipped = extract(args.hlo, include_fused_dots=args.include_fused_dots)
    samples = calibration_samples(args.calibration)
    shapes = []
    for coordinates, count in sorted(
        rows.items(), key=lambda item: (-item[1], item[0])
    ):
        dtype = coordinates[0]
        mnk = coordinates[1:4]
        lhs_last, rhs_last = coordinates[4:]
        calibrated = coverage(dtype, mnk, lhs_last, rhs_last, samples)
        static_flops = count * 2 * product(mnk)
        shapes.append(
            {
                "dtype": dtype,
                "m": mnk[0],
                "n": mnk[1],
                "k": mnk[2],
                "lhs_contracting_last": lhs_last,
                "rhs_contracting_last": rhs_last,
                "orientation": ("n" if lhs_last else "t")
                + ("t" if rhs_last else "n"),
                "static_call_count": count,
                "static_flops": static_flops,
                "calibration": calibrated,
                "calibrated_static_seconds": (
                    static_flops / calibrated["idw_flop_per_second"]
                    if calibrated else None
                ),
            }
        )
    result = {
        "schema_version": 1,
        "hlo": str(args.hlo),
        "matmul_static_call_count": sum(rows.values()),
        "distinct_mnk_count": len(rows),
        "skipped_call_count": len(skipped),
        "calibrated_static_seconds": sum(
            row["calibrated_static_seconds"] or 0.0 for row in shapes
        ),
        "skipped": skipped,
        "mnk": shapes,
    }
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()

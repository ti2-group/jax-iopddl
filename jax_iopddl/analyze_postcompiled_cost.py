#!/usr/bin/env python3
"""Replace pre-SPMD reshard estimates with calibrated final-HLO collectives.

The auto-sharding graph cannot see collectives inserted later by GSPMD.  This
tool keeps the selected plan's calibrated node cost, parses every collective
in the final optimized HLO, and prices those concrete operations with the same
hardware calibration.  It is analytical compiler feedback: no measured model
runtime is used.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import re
from pathlib import Path

try:
    from .analyze_compiled_hlo_mnk import (
        ARRAY_SHAPE, CUSTOM_CALL, NAME, OPERAND_NAME, SHAPE, array_dimensions,
        array_dtype, coverage, extract, local_mnk, product,
    )
    from .analyze_compiled_hlo_convolution import extract as extract_convolutions
    from .cost_model import kernel_launch_nanoseconds
except ImportError:  # Direct script execution.
    from analyze_compiled_hlo_mnk import (
        ARRAY_SHAPE, CUSTOM_CALL, NAME, OPERAND_NAME, SHAPE, array_dimensions,
        array_dtype, coverage, extract, local_mnk, product,
    )
    from analyze_compiled_hlo_convolution import extract as extract_convolutions
    from cost_model import kernel_launch_nanoseconds


DTYPE_BYTES = {
    "pred": 1,
    "s8": 1,
    "u8": 1,
    "bf16": 2,
    "f16": 2,
    "s16": 2,
    "u16": 2,
    "f32": 4,
    "f64": 8,
    "s32": 4,
    "s64": 8,
    "u32": 4,
    "u64": 8,
}
ARRAY = re.compile(
    r"(?P<dtype>pred|bf16|f16|f32|f64|s8|s16|s32|s64|u8|u16|u32|u64)"
    r"\[(?P<dims>[0-9,]*)\]"
)
COLLECTIVE = re.compile(
    r"\b(?P<kind>all-gather|all-reduce|all-to-all|reduce-scatter|"
    r"collective-permute)(?P<async_start>-start)?\("
)
LAYOUT_ARRAY = re.compile(
    r"(?:pred|bf16|f16|f32|f64|s8|s16|s32|s64|u8|u16|u32|u64)"
    r"\[[0-9,]*\]\{[^}]*\}"
)
HLO_OPERAND = re.compile(r"%[A-Za-z0-9_.-]+(?:#\d+)?")
GEMMA_FLASH_KEY = re.compile(
    r"\bgemma_flash_b\d+_q\d+_k\d+_kv(?P<kv>\d+)_g(?P<groups>\d+)"
    r"_d\d+_w\d+_c[01]_(?:bfloat16|float16)\b"
)
TRITON_CUSTOM_CALLS = {"__gpu$xla.gpu.triton", "triton_kernel_call"}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def array_bytes(dtype: str, dimensions: str) -> int:
    extents = tuple(map(int, dimensions.split(","))) if dimensions else ()
    return DTYPE_BYTES[dtype] * math.prod(extents)


def local_gemma_flash_key(key, result_shape):
    # SPMD lowering can retain the outer call's global metadata. The Triton
    # result, in contrast, is always the actual rank-local B,T,heads,D array.
    result = ARRAY.match(result_shape)
    if not result:
        raise ValueError(f"unrecognized FlashAttention result shape: {result_shape}")
    dimensions = tuple(map(int, result["dims"].split(",")))
    groups = int(key["groups"])
    if len(dimensions) != 4 or dimensions[2] % groups:
        raise ValueError(f"unexpected FlashAttention result shape: {result_shape}")
    offset = key.start()
    return key[0][:key.start("kv") - offset] + str(dimensions[2] // groups) + key[0][key.end("kv") - offset:]


def record_result_bytes(
    definitions: dict[str, int], name: str, result_shape: str
) -> int:
    """Record aggregate and tuple-element byte sizes for an HLO result.

    XLA's optimized text format addresses tuple elements as ``%value#N``.
    Treating that spelling as ``%value`` charges every element of a loop-state
    tuple to a scalar or small-array consumer and can overestimate recurrent
    workloads by orders of magnitude.
    """
    elements = [array_bytes(*match.groups()) for match in ARRAY.finditer(
        result_shape
    )]
    definitions[name] = sum(elements)
    for index, size in enumerate(elements):
        definitions[f"{name}#{index}"] = size
    return definitions[name]


def output_bytes(line: str, collective: re.Match[str]) -> int:
    result_shape = line[line.index("=") + 1:collective.start()].strip()
    if collective["async_start"]:
        # Async collective handles are (input_buffers, output_buffers, contexts...).
        # Only the output determines the payload, even when it is itself a tuple.
        depth = 0
        begin = None
        for index, char in enumerate(result_shape):
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            if char == "," and depth == 1 and begin is None:
                begin = index + 1
            elif begin is not None and (depth == 0 or (char == "," and depth == 1)):
                result_shape = result_shape[begin:index]
                break
        else:
            raise ValueError(f"cannot find output buffers in collective handle: {result_shape}")
    return sum(array_bytes(*match.groups()) for match in ARRAY.finditer(result_shape))


def group_size(line: str) -> int:
    mesh_group = re.search(
        r"replica_groups=mesh\[(?P<axes>[^]]+)\]\s*\{(?P<selected>[^}]+)\}",
        line,
    )
    if mesh_group:
        extents = {
            name: int(extent)
            for name, extent in re.findall(
                r"'([^']+)'=(\d+)", mesh_group.group("axes")
            )
        }
        selected = re.findall(r"'([^']+)'", mesh_group.group("selected"))
        if selected and all(axis in extents for axis in selected):
            return math.prod(extents[axis] for axis in selected)
    tiled = re.search(r"replica_groups=\[(\d+),(\d+)\]", line)
    if tiled:
        return int(tiled.group(2))
    # Optimized HLO may materialize the replica groups instead of retaining
    # the compact mesh/iota representation, for example
    # replica_groups={{0,1,2,3},{4,5,6,7}}.
    explicit = re.search(r"replica_groups=\{\{([^}]*)\}", line)
    if explicit:
        members = [item.strip() for item in explicit.group(1).split(",")]
        members = [item for item in members if item]
        if members:
            return len(members)
    if "source_target_pairs=" in line:
        # Recover the largest concurrent ring/chain from explicit source to
        # target pairs.  XLA commonly emits several independent rings in one
        # collective-permute, so counting all device ids as one group would
        # select the wrong topology profile.
        pair_text = line.split("source_target_pairs=", 1)[1]
        pairs = [(int(left), int(right)) for left, right in re.findall(
            r"\{(\d+),(\d+)\}", pair_text
        )]
        if pairs:
            neighbors: dict[int, set[int]] = collections.defaultdict(set)
            for left, right in pairs:
                neighbors[left].add(right)
                neighbors[right].add(left)
            largest = 0
            remaining = set(neighbors)
            while remaining:
                pending = [remaining.pop()]
                component = set(pending)
                while pending:
                    node = pending.pop()
                    unseen = neighbors[node] - component
                    component.update(unseen)
                    remaining.difference_update(unseen)
                    pending.extend(unseen)
                largest = max(largest, len(component))
            return largest
    raise ValueError(f"cannot infer collective group size: {line[:240]}")


def profiles(calibration: dict) -> dict[tuple[int, str], list[dict]]:
    result: dict[tuple[int, str], list[dict]] = collections.defaultdict(list)
    axes = list(calibration["axes"])
    axes.extend(calibration.get("postcompiled_collective_axes", []))
    for axis in axes:
        size = int(axis["size"])
        for group in axis["groups"]:
            for kind, profile in group.get("collectives", {}).items():
                result[(size, kind)].append(profile)
    return result


def price(profile_rows: list[dict], payload_bytes: float) -> float:
    return max(
        float(row["alpha_nanoseconds"])
        + float(row["beta_nanoseconds_per_byte"])
        * float(row["formula_byte_factor"])
        * payload_bytes
        for row in profile_rows
    )


def computation_blocks(hlo_text: str) -> dict[str, str]:
    """Return final-HLO computation bodies keyed by their unquoted names."""
    result = {}
    current = None
    start = None
    depth = 0
    lines = hlo_text.splitlines()
    for index, line in enumerate(lines):
        if current is None:
            header = re.match(r"^(?:ENTRY\s+)?%([^ (]+)\s*\(", line)
            if header and line.rstrip().endswith("{"):
                current = header.group(1)
                start = index
                depth = line.count("{") - line.count("}")
            continue
        depth += line.count("{") - line.count("}")
        if depth == 0:
            result[current] = "\n".join(lines[start:index + 1])
            current = None
            start = None
    return result


def fusion_compulsory_traffic(
    computation: str, outer_operand_bytes: list[int], outer_result_bytes: int
) -> tuple[int, dict]:
    """Estimate bytes actually touched by one fused GPU kernel.

    Final HLO represents an in-place cache update as a full-sized result and a
    token lookup as a full-sized operand.  The generated kernel touches only
    the update/slice region.  Recover those regions from the called fusion
    computation so decode loops are not charged for copying the whole cache.
    """
    definitions: dict[str, int] = {}
    parameter_item_bytes: dict[int, int] = {}
    # None means that some path consumes the complete parameter.  An integer
    # is a conservative upper bound on bytes touched by access-limiting ops.
    source_access: dict[str, dict[int, int | None]] = {}
    root_access: dict[int, int | None] = {}
    limited_operations = collections.Counter()
    reused_access_paths = 0
    dus_base_parameter = None
    dus_update_bytes = None
    scatter_base_parameter = None
    scatter_update_bytes = None
    address_only_dynamic_slice = False

    def merge_accesses(
        accesses: list[dict[int, int | None]],
    ) -> dict[int, int | None]:
        nonlocal reused_access_paths
        merged: dict[int, int | None] = {}
        for access in accesses:
            for parameter, touched in access.items():
                if parameter not in merged:
                    merged[parameter] = touched
                elif merged[parameter] is None or touched is None:
                    merged[parameter] = None
                else:
                    # Compulsory traffic is the union of source regions, not
                    # one HBM read for every expression-tree reference.  The
                    # exact offsets are generally dynamic, so use the larger
                    # access window.  This is exact for the common fused
                    # x+x / compare-select / repeated-token-slice cases and
                    # models the cache reuse available to other overlaps.
                    merged[parameter] = max(merged[parameter], touched)
                    reused_access_paths += 1
        return merged

    def limited_access(
        access: dict[int, int | None], touched_elements: int,
    ) -> dict[int, int | None]:
        result = {}
        for parameter, previous in access.items():
            cap = touched_elements * parameter_item_bytes.get(parameter, 1)
            result[parameter] = cap if previous is None else min(previous, cap)
        return result

    for line in computation.splitlines()[1:]:
        definition = re.match(r"\s*(?:ROOT\s+)?(%[^ ]+)\s*=\s*(.*)", line)
        if definition is None:
            continue
        name, right = definition.groups()
        operation = re.search(r"\s([A-Za-z][A-Za-z0-9_-]*)\(", right)
        if operation is None:
            continue
        result_shape = right[:operation.start()]
        result_arrays = list(ARRAY.finditer(result_shape))
        result_bytes = sum(array_bytes(*match.groups()) for match in result_arrays)
        result_elements = sum(
            math.prod(map(int, match.group("dims").split(",")))
            if match.group("dims") else 1
            for match in result_arrays
        )
        definitions[name] = result_bytes
        parameter = re.search(r"\bparameter\((\d+)\)", right)
        arguments = right[operation.end():].split(")", 1)[0]
        operands = HLO_OPERAND.findall(arguments)
        if parameter:
            parameter_number = int(parameter.group(1))
            source_access[name] = {parameter_number: None}
            if result_arrays:
                parameter_item_bytes[parameter_number] = DTYPE_BYTES[
                    result_arrays[0].group("dtype")
                ]
        else:
            operand_accesses = [source_access.get(operand, {}) for operand in operands]
            source_access[name] = merge_accesses(operand_accesses)

        opcode = operation.group(1)
        if opcode in ("dynamic-slice", "slice", "gather") and operands:
            limited = limited_access(
                source_access.get(operands[0], {}), result_elements
            )
            source_access[name] = merge_accesses(
                [limited]
                + [source_access.get(operand, {}) for operand in operands[1:]]
            )
            limited_operations[opcode] += 1
        if opcode == "dynamic-update-slice" and len(operands) >= 2:
            base, update = operands[:2]
            base_sources = source_access.get(base, {})
            if len(base_sources) == 1:
                dus_base_parameter = next(iter(base_sources))
                dus_update_bytes = definitions.get(update)
        if opcode == "scatter" and len(operands) >= 3:
            base, update = operands[0], operands[-1]
            base_sources = source_access.get(base, {})
            if len(base_sources) == 1:
                scatter_base_parameter = next(iter(base_sources))
                scatter_update_bytes = definitions.get(update)
                if scatter_update_bytes is not None:
                    item_bytes = parameter_item_bytes.get(
                        scatter_base_parameter, 1
                    )
                    update_elements = max(1, scatter_update_bytes // item_bytes)
                    source_access[name] = merge_accesses([
                        limited_access(base_sources, update_elements),
                        *[
                            source_access.get(operand, {})
                            for operand in operands[1:]
                        ],
                    ])
                    limited_operations["scatter"] += 1
        if line.lstrip().startswith("ROOT "):
            root_access = source_access.get(name, {})
            # The GPU dynamic-slice thunk writes this backend configuration
            # when it can turn the slice into an address calculation for a
            # consumer (not a copy kernel).  Although final HLO still spells
            # this as a fusion, it has no independent launch or HBM traffic.
            address_only_dynamic_slice = (
                opcode == "dynamic-slice"
                and '"dynamic_slice_config"' in right
            )

    adjusted = list(outer_operand_bytes)
    access_limited_parameters = {}
    for parameter, touched_bytes in root_access.items():
        if parameter < len(adjusted) and touched_bytes is not None:
            adjusted[parameter] = min(adjusted[parameter], touched_bytes)
            access_limited_parameters[parameter] = adjusted[parameter]
    result_bytes = outer_result_bytes
    if dus_base_parameter is not None and dus_base_parameter < len(adjusted):
        # Buffer assignment aliases the base and result for a root DUS; the
        # generated kernel reads/writes only the update window.
        adjusted[dus_base_parameter] = 0
        if dus_update_bytes is not None:
            result_bytes = min(result_bytes, dus_update_bytes)
    if (
        scatter_base_parameter is not None
        and scatter_base_parameter < len(adjusted)
        and scatter_update_bytes is not None
    ):
        # XLA lowers a root scatter in place.  Only indexed elements of the
        # base are read/updated; untouched elements are neither copied nor
        # read by the kernel.
        adjusted[scatter_base_parameter] = min(
            adjusted[scatter_base_parameter], scatter_update_bytes
        )
        result_bytes = min(result_bytes, scatter_update_bytes)
    return sum(adjusted) + result_bytes, {
        "dynamic_slice_parameters": access_limited_parameters,
        "access_limited_parameters": access_limited_parameters,
        "limited_operations": dict(limited_operations),
        "reused_access_paths": reused_access_paths,
        "address_only_dynamic_slice": address_only_dynamic_slice,
        "dynamic_update_slice_base_parameter": dus_base_parameter,
        "dynamic_update_slice_update_bytes": dus_update_bytes,
        "scatter_base_parameter": scatter_base_parameter,
        "scatter_update_bytes": scatter_update_bytes,
        "conversion_rooted": bool(re.search(
            r"^\s*ROOT\s+%[^ ]+\s*=.*\sconvert\(",
            computation, re.MULTILINE,
        )),
    }


def computation_multipliers(hlo_text: str) -> tuple[dict[int, int], dict]:
    """Infer dynamic execution counts for entry and known-trip-count loops."""
    lines = hlo_text.splitlines()
    computation_by_line: dict[int, str] = {}
    current = None
    entry = None
    for line_number, line in enumerate(lines, 1):
        header = re.match(r"^(ENTRY\s+)?%([^ (]+)\s*\(", line)
        if header and line.rstrip().endswith("{"):
            current = header.group(2)
            if header.group(1):
                entry = current
            continue
        if line == "}":
            current = None
            continue
        if current is not None:
            computation_by_line[line_number] = current
    if entry is None:
        raise ValueError("final HLO has no ENTRY computation")

    loops = []
    for line_number, line in enumerate(lines, 1):
        if " while(" not in line or "known_trip_count" not in line:
            continue
        body = re.search(r"body=%([^,}\s]+)", line)
        condition = re.search(r"condition=%([^,}\s]+)", line)
        trip_count = re.search(r'known_trip_count":\{"n":"(\d+)"', line)
        parent = computation_by_line.get(line_number)
        if body and condition and trip_count and parent:
            loops.append({
                "parent": parent,
                "body": body.group(1),
                "condition": condition.group(1),
                "trip_count": int(trip_count.group(1)),
            })

    computation_counts = collections.Counter({entry: 1})
    pending = list(loops)
    while pending:
        progressed = False
        for loop in list(pending):
            parent_count = computation_counts.get(loop["parent"], 0)
            if not parent_count:
                continue
            computation_counts[loop["body"]] += parent_count * loop["trip_count"]
            # `known_trip_count` is consumed by the GPU while-loop thunk.  It
            # submits the body exactly n times and does not launch the HLO
            # condition computation n+1 times.  Charging those scalar fusions
            # produced phantom kernels (visible as a precise n+1 discrepancy
            # against Nsight traces).
            computation_counts.setdefault(loop["condition"], 0)
            pending.remove(loop)
            progressed = True
        if not progressed:
            break
    line_counts = {
        line_number: int(computation_counts.get(computation, 0))
        for line_number, computation in computation_by_line.items()
    }
    return line_counts, {
        "entry": entry,
        "computation_counts": dict(computation_counts),
        "known_trip_count_loops": loops,
        "elided_known_trip_condition_invocations": sum(
            computation_counts.get(loop["parent"], 0)
            * (loop["trip_count"] + 1)
            for loop in loops
        ),
        "unresolved_loop_count": len(pending),
    }


def collective_costs(
    hlo: Path, calibration: dict, line_multipliers: dict[int, int]
) -> dict:
    available = profiles(calibration)
    nanoseconds = collections.Counter()
    counts = collections.Counter()
    payloads = collections.Counter()
    fallbacks = collections.Counter()
    for line_number, line in enumerate(hlo.read_text().splitlines(), 1):
        match = COLLECTIVE.search(line)
        if not match or "=" not in line:
            continue
        multiplier = line_multipliers.get(line_number, 0)
        if multiplier == 0:
            continue
        kind = match.group("kind")
        size = group_size(line)
        result_bytes = output_bytes(line, match)
        payload = float(result_bytes)
        if kind == "all-gather":
            payload /= size
        elif kind == "reduce-scatter":
            payload *= size
        calibration_kind = kind.replace("-", "_")
        rows = available.get((size, calibration_kind))
        if not rows and kind == "collective-permute":
            # Halo shifts may form length-three chains even though the device
            # mesh has only axis extents two and four.  Use the conservative
            # envelope of every measured ppermute topology rather than
            # pretending this is an all-to-all or dropping the operation.
            rows = [
                row
                for (extent, measured_kind), candidates in available.items()
                if measured_kind == "collective_permute"
                for row in candidates
            ]
            if rows:
                fallbacks[f"collective_permute_group_{size}_to_envelope"] += 1
        if not rows and kind == "collective-permute":
            # Old profiles did not measure ppermute.  Keep the fallback
            # explicit; current profiles should contain collective_permute.
            rows = available.get((size, "all_to_all"))
            fallbacks["collective_permute_to_all_to_all"] += 1
        if not rows:
            raise ValueError(
                f"no {calibration_kind} calibration for group size {size}"
            )
        nanoseconds[kind] += multiplier * price(rows, payload)
        counts[kind] += multiplier
        payloads[kind] += multiplier * payload
    return {
        "counts": dict(counts),
        "payload_bytes": {key: int(value) for key, value in payloads.items()},
        "seconds": {key: value / 1e9 for key, value in nanoseconds.items()},
        "total_seconds": sum(nanoseconds.values()) / 1e9,
        "fallbacks": dict(fallbacks),
    }


def convolution_coverage(coordinates: tuple, samples: list[dict]) -> dict | None:
    """Interpolate the measured cuDNN table in logical log-shape space."""
    kind, batch, height, width, cin, cout, kh, kw = coordinates
    query = (batch, height * width, cin, cout, kh * kw)
    names = (
        "batch", "spatial", "input_channels", "output_channels",
        "kernel_spatial",
    )
    candidates = [
        row for row in samples
        if row.get("kind", "forward") == kind
    ]
    if not candidates:
        return None
    distances = sorted((
        (
            math.sqrt(sum(
                math.log2(value / float(row[name])) ** 2
                for value, name in zip(query, names, strict=True)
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
            sum(
                weight * math.log(float(row["effective_flop_per_second"]))
                for weight, (_, row) in zip(weights, neighbors, strict=True)
            ) / sum(weights)
        )
    return {
        "nearest_log2_distance": distances[0][0],
        "nearest_sample": {
            name: int(distances[0][1][name]) for name in names
        },
        "idw_flop_per_second": throughput,
    }


def _textproto_blocks(text: str, token: str) -> list[str]:
    """Return balanced textproto blocks while respecting quoted byte strings."""
    result = []
    position = 0
    while True:
        start = text.find(token, position)
        if start < 0:
            return result
        index = start + len(token)
        depth = 1
        quoted = False
        escaped = False
        while index < len(text) and depth:
            character = text[index]
            if quoted:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    quoted = False
            elif character == '"':
                quoted = True
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
            index += 1
        if depth:
            raise ValueError(f"unterminated {token.strip()} block")
        result.append(text[start:index])
        position = index


def _varint(value: bytes, index: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = value[index]
        index += 1
        result |= (byte & 0x7f) << shift
        if byte < 0x80:
            return result, index
        shift += 7


def _autotune_instruction_bytes(block: str) -> bytes | None:
    encoded = re.search(r'value: ("(?:\\.|[^"\\])*")', block)
    if encoded is None:
        return None
    return ast.literal_eval("b" + encoded.group(1))


def _protobuf_fields(value: bytes):
    """Yield the fields needed from an embedded autotune HLO proto."""
    index = 0
    while index < len(value):
        tag, index = _varint(value, index)
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            field, index = _varint(value, index)
        elif wire == 1:
            field, index = value[index:index + 8], index + 8
        elif wire == 2:
            size, index = _varint(value, index)
            field, index = value[index:index + size], index + size
        elif wire == 5:
            field, index = value[index:index + 4], index + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield number, wire, field


def _autotune_instruction_name(block: str) -> str | None:
    value = _autotune_instruction_bytes(block)
    if value is None:
        return None
    if not value or value[0] != 0x0a:  # HloInstructionProto.name, field 1.
        return None
    length, start = _varint(value, 1)
    return value[start:start + length].decode()


def _shape_dimensions(shape: bytes) -> tuple[int, ...] | None:
    fields = list(_protobuf_fields(shape))
    # Tuple custom calls (cuDNN output, workspace) store their result arrays as
    # repeated ShapeProto field 4.  The first element is the numerical result.
    tuple_shapes = [value for number, wire, value in fields
                    if number == 4 and wire == 2]
    if tuple_shapes:
        return _shape_dimensions(tuple_shapes[0])
    dimensions = []
    for number, wire, value in fields:
        if number != 3:
            continue
        if wire == 0:
            dimensions.append(value)
        elif wire == 2:
            index = 0
            while index < len(value):
                dimension, index = _varint(value, index)
                dimensions.append(dimension)
    return tuple(dimensions) if dimensions else ()


def _autotune_instruction_result_dimensions(
    block: str,
) -> tuple[int, ...] | None:
    value = _autotune_instruction_bytes(block)
    if value is None:
        return None
    shape = next((field for number, wire, field in _protobuf_fields(value)
                  if number == 3 and wire == 2), None)
    return _shape_dimensions(shape) if shape is not None else None


def _hlo_result_dimensions(line: str) -> tuple[int, ...] | None:
    if "=" not in line:
        return None
    shape = LAYOUT_ARRAY.search(line.split("=", 1)[1])
    if shape is None:
        return None
    match = re.search(r"\[([0-9,]*)\]", shape.group(0))
    if match is None:
        return None
    return tuple(map(int, match.group(1).split(","))) if match.group(1) else ()


def _convolution_key(
    line: str, definitions: dict[str, str]
) -> tuple[str, str, str, str, str] | None:
    target = re.search(r'custom_call_target="([^"]+)"', line)
    call = re.search(r"custom-call\(([^)]*)\)", line)
    result = LAYOUT_ARRAY.search(line.split("=", 1)[1]) if "=" in line else None
    if target is None or call is None or result is None:
        return None
    operands = re.findall(r"%[A-Za-z0-9_.-]+", call.group(1))[:2]
    if len(operands) != 2 or any(operand not in definitions for operand in operands):
        return None
    window = re.search(r"window=\{([^}]*)\}", line)
    return (
        target.group(1), result.group(0), definitions[operands[0]],
        definitions[operands[1]], window.group(1) if window else "",
    )


def autotuned_convolution_costs(
    hlo: Path, logs: Path, line_multipliers: dict[int, int]
) -> dict:
    """Price selected cuDNN calls with XLA's compile-time autotune probes."""
    hlo_text = hlo.read_text()
    definitions: dict[str, str] = {}
    instruction_lines: dict[str, str] = {}
    convolution_lines = []
    for line_number, line in enumerate(hlo_text.splitlines(), 1):
        definition = re.match(r"\s*(?:ROOT\s+)?(%[^ ]+)\s*=\s*(.*)", line)
        if definition is None:
            continue
        name, right = definition.groups()
        shape = LAYOUT_ARRAY.search(right)
        if shape:
            definitions[name] = shape.group(0)
        instruction_lines[name.lstrip("%")] = line
        if 'custom_call_target="__cudnn$conv' in line:
            multiplier = line_multipliers.get(line_number, 0)
            if multiplier:
                convolution_lines.append((line, multiplier))

    representative_times: dict[tuple, int] = {}
    parsed_log_count = 0
    for block in _textproto_blocks(logs.read_text(), "logs {"):
        name = _autotune_instruction_name(block)
        if name is None or "cudnn" not in name or name not in instruction_lines:
            continue
        # Discovery and recurrent compilations can reuse instruction names in
        # one append-only autotune log.  Name-only matching attributed a slow
        # discovery convolution to an unrelated final-HLO call and inflated
        # U-Net's predicted convolution time by 3.4x.  The embedded instruction
        # proto contains the concrete result shape, so require it to match.
        if (_autotune_instruction_result_dimensions(block) !=
                _hlo_result_dimensions(instruction_lines[name])):
            continue
        durations = []
        for result in _textproto_blocks(block, "results {"):
            if "failure {" in result:
                continue
            nanoseconds = re.search(
                r"run_time\s*\{[^}]*nanos:\s*(\d+)", result, re.DOTALL
            )
            seconds = re.search(
                r"run_time\s*\{[^}]*seconds:\s*(\d+)", result, re.DOTALL
            )
            if nanoseconds or seconds:
                durations.append(
                    (int(seconds.group(1)) if seconds else 0) * 1_000_000_000
                    + (int(nanoseconds.group(1)) if nanoseconds else 0)
                )
        key = _convolution_key(instruction_lines[name], definitions)
        if durations and key is not None:
            parsed_log_count += 1
            duration = min(durations)
            if key in representative_times:
                representative_times[key] = max(
                    representative_times[key], duration
                )
            else:
                representative_times[key] = duration

    missing = collections.Counter()
    total_nanoseconds = 0
    dynamic_calls = 0
    for line, multiplier in convolution_lines:
        dynamic_calls += multiplier
        key = _convolution_key(line, definitions)
        if key not in representative_times:
            missing[str(key)] += multiplier
        else:
            total_nanoseconds += multiplier * representative_times[key]
    return {
        "source": str(logs),
        "model": "xla_compile_time_autotune_selected_custom_call",
        "convolution_static_calls": len(convolution_lines),
        "convolution_calls": dynamic_calls,
        "distinct_calibrated_keys": len(representative_times),
        "representative_log_count": parsed_log_count,
        "missing": dict(missing),
        "seconds": total_nanoseconds / 1e9,
        "complete": not missing,
    }


def autotuned_gemm_costs(
    hlo: Path, logs: Path, line_multipliers: dict[int, int],
    fallback_seconds: dict[tuple, float],
) -> dict:
    """Price cuBLAS calls with representative XLA compile-time probes."""
    shapes = {}
    instruction_keys = {}
    instruction_result_dimensions = {}
    instruction_multipliers = {}
    for line_number, line in enumerate(hlo.read_text().splitlines(), 1):
        shape_match = SHAPE.match(line)
        if shape_match:
            shapes[shape_match.group("name")] = shape_match.group("shape")
        else:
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
                for index, shape in enumerate(ARRAY_SHAPE.findall(result)):
                    shapes[f"{definition.group('name')}#{index}"] = shape
        if 'custom_call_target="__cublas$lt$matmul"' not in line:
            continue
        definition = re.match(r"\s*(?:ROOT\s+)?(%[^ ]+)\s*=", line)
        call = CUSTOM_CALL.search(line)
        operands = re.findall(OPERAND_NAME, call.group("operands")) \
            if call else []
        try:
            lhs = array_dimensions(shapes[operands[0]])
            rhs = array_dimensions(shapes[operands[1]])
            key = (array_dtype(shapes[operands[0]]),) + local_mnk(lhs, rhs, line)
        except (IndexError, KeyError, ValueError):
            continue
        name = definition.group(1).lstrip("%") if definition else None
        if name:
            instruction_keys[name] = key
            instruction_result_dimensions[name] = _hlo_result_dimensions(line)
            instruction_multipliers[name] = line_multipliers.get(line_number, 0)

    representative_times = {}
    parsed_log_count = 0
    for block in _textproto_blocks(logs.read_text(), "logs {"):
        name = _autotune_instruction_name(block)
        if name not in instruction_keys:
            continue
        if (_autotune_instruction_result_dimensions(block) !=
                instruction_result_dimensions[name]):
            continue
        durations = []
        for result in _textproto_blocks(block, "results {"):
            if "failure {" in result:
                continue
            nanoseconds = re.search(
                r"run_time\s*\{[^}]*nanos:\s*(\d+)", result, re.DOTALL
            )
            seconds = re.search(
                r"run_time\s*\{[^}]*seconds:\s*(\d+)", result, re.DOTALL
            )
            if nanoseconds or seconds:
                durations.append(
                    (int(seconds.group(1)) if seconds else 0) * 1_000_000_000
                    + (int(nanoseconds.group(1)) if nanoseconds else 0)
                )
        if durations:
            parsed_log_count += 1
            key = instruction_keys[name]
            duration = min(durations)
            representative_times[key] = max(
                duration, representative_times.get(key, 0)
            )

    missing = collections.Counter()
    missing_without_fallback = collections.Counter()
    total_nanoseconds = 0
    fallback_total_seconds = 0.0
    dynamic_calls = 0
    for name, key in instruction_keys.items():
        multiplier = instruction_multipliers[name]
        if not multiplier:
            continue
        dynamic_calls += multiplier
        if key not in representative_times:
            missing[str(key)] += multiplier
            if key not in fallback_seconds:
                missing_without_fallback[str(key)] += multiplier
        else:
            total_nanoseconds += multiplier * representative_times[key]
    for key in set(instruction_keys.values()):
        if key not in representative_times:
            fallback_total_seconds += fallback_seconds.get(key, 0.0)
    return {
        "source": str(logs),
        "model": "xla_compile_time_autotune_selected_cublas_call",
        "gemm_calls": dynamic_calls,
        "distinct_calibrated_keys": len(representative_times),
        "representative_log_count": parsed_log_count,
        "missing": dict(missing),
        "missing_without_calibrated_fallback": dict(missing_without_fallback),
        "autotuned_seconds": total_nanoseconds / 1e9,
        "fallback_seconds": fallback_total_seconds,
        "seconds": total_nanoseconds / 1e9 + fallback_total_seconds,
        # An autotune log contains only the shapes for which XLA launched a
        # compile-time probe. A missing representative is still completely
        # priced when the hardware calibration supplies its shape/orientation
        # fallback; do not discard the more accurate final-HLO prediction in
        # that case.
        "complete": not missing_without_fallback,
    }


def triton_autotune_times(logs: Path | None) -> dict[tuple, int]:
    """Best successful Triton benchmark for each logged instruction and shape."""
    times = {}
    if logs is None:
        return times
    for block in _textproto_blocks(logs.read_text(), "logs {"):
        key = (_autotune_instruction_name(block), _autotune_instruction_result_dimensions(block))
        durations = []
        for result in _textproto_blocks(block, "results {"):
            if "triton {" not in result or "failure {" in result:
                continue
            runtime = re.search(r"run_time\s*\{([^}]*)\}", result)
            if runtime is None:
                continue
            values = dict(re.findall(r"\b(seconds|nanos):\s*(\d+)", runtime[1]))
            duration = int(values.get("seconds", 0)) * 1_000_000_000 + int(values.get("nanos", 0))
            if duration > 0:
                durations.append(duration)
        if durations and key[0] is not None and key[1] is not None:
            times[key] = max(min(durations), times.get(key, 0))
    return times


def kernel_costs(
    hlo: Path, calibration: dict, line_multipliers: dict[int, int],
    autotune_logs: Path | None = None,
) -> dict:
    """Price final-HLO GEMMs, cuDNN convolutions, and fused memory traffic."""
    kernel = calibration["kernel"]
    samples = kernel.get("gemm_samples", [])
    gemm_rows, skipped = extract(hlo, line_multipliers)
    gemm_seconds = 0.0
    gemm_seconds_by_coordinates = {}
    gemm_calls = 0
    missing = []
    for coordinates, count in gemm_rows.items():
        dtype = coordinates[0]
        mnk = coordinates[1:4]
        lhs_last, rhs_last = coordinates[4:]
        calibrated = coverage(dtype, mnk, lhs_last, rhs_last, samples)
        if calibrated is None:
            missing.append({
                "dtype": dtype,
                "mnk": list(mnk),
                "lhs_contracting_last": lhs_last,
                "rhs_contracting_last": rhs_last,
                "count": count,
            })
            continue
        gemm_calls += count
        seconds = (
            count * 2 * product(mnk) / calibrated["idw_flop_per_second"]
        )
        gemm_seconds += seconds
        gemm_seconds_by_coordinates[coordinates] = seconds

    convolution_rows, convolution_skipped = extract_convolutions(
        hlo, line_multipliers
    )
    convolution_samples = kernel.get(
        "postcompiled_conv_samples", kernel.get("conv_samples", [])
    )
    convolution_seconds = 0.0
    convolution_calls = 0
    convolution_missing = []
    convolution_shapes = []
    for coordinates, count in convolution_rows.items():
        calibrated = convolution_coverage(coordinates, convolution_samples)
        kind, batch, height, width, cin, cout, kh, kw = coordinates
        static_flops = count * 2 * batch * height * width * cin * cout * kh * kw
        row = {
            "kind": kind,
            "batch": batch,
            "spatial": height * width,
            "input_channels": cin,
            "output_channels": cout,
            "kernel_spatial": kh * kw,
            "count": count,
            "static_flops": static_flops,
            "calibration": calibrated,
        }
        if calibrated is None:
            convolution_missing.append(row)
            continue
        seconds = static_flops / calibrated["idw_flop_per_second"]
        row["seconds"] = seconds
        convolution_shapes.append(row)
        convolution_calls += count
        convolution_seconds += seconds
    calibrated_convolution_seconds = convolution_seconds
    autotuned_convolutions = None
    calibrated_gemm_seconds = gemm_seconds
    autotuned_gemms = None
    if autotune_logs is not None:
        autotuned_gemms = autotuned_gemm_costs(
            hlo, autotune_logs, line_multipliers, gemm_seconds_by_coordinates
        )
        gemm_seconds = autotuned_gemms["seconds"]
        autotuned_convolutions = autotuned_convolution_costs(
            hlo, autotune_logs, line_multipliers
        )
        if autotuned_convolutions["complete"]:
            convolution_seconds = autotuned_convolutions["seconds"]

    # A final HLO fusion is one launched kernel.  Its conservative compulsory
    # traffic is each distinct input buffer plus its result buffers.  This
    # avoids charging every pre-fusion elementwise node and is the essential
    # correction for XLA's large Gemma/ITX fusions.
    definitions: dict[str, int] = {}
    fusion_bytes = 0
    fusion_calls = 0
    missing_operands = 0
    hlo_text = hlo.read_text()
    computations = computation_blocks(hlo_text)
    fusion_semantic_adjustments = collections.Counter()
    fusion_bytes_by_computation = collections.Counter()
    fusion_conversion_bytes = 0
    delegated_fusion_calls = 0
    fused_int8_matmul_calls = 0
    triton_times = triton_autotune_times(autotune_logs)
    triton_fused_int8_calls = 0
    triton_fused_int8_ns = 0
    custom_targets = collections.Counter()
    measured_flash = kernel.get("gemma_flash_attention_ns", {})
    flash_calls = collections.Counter()
    flash_missing = collections.Counter()
    priced_custom_targets = collections.Counter()
    flash_ns = 0
    library_custom_targets = {
        "__cublas$lt$matmul",
        "__cudnn$convForward",
        "__cudnn$convBackwardInput",
        "__cudnn$convBackwardFilter",
    }
    for line_number, line in enumerate(hlo_text.splitlines(), 1):
        definition = re.match(r"\s*(?:ROOT\s+)?(%[^ ]+)\s*=\s*(.*)", line)
        if not definition:
            continue
        name, right = definition.groups()
        operation = re.search(r"\s([A-Za-z][A-Za-z0-9_-]*)\(", right)
        if operation is None:
            continue
        result_shape = right[:operation.start()]
        result_bytes = record_result_bytes(definitions, name, result_shape)
        if operation.group(1) != "fusion":
            multiplier = line_multipliers.get(line_number, 0)
            for target in re.findall(r'custom_call_target="([^"]+)', line):
                custom_targets[target] += multiplier
                if multiplier and target in TRITON_CUSTOM_CALLS and (key := GEMMA_FLASH_KEY.search(line)):
                    shape = local_gemma_flash_key(key, result_shape)
                    if (kernel_ns := measured_flash.get(shape, 0)) > 0:
                        flash_calls[shape] += multiplier
                        flash_ns += kernel_ns * multiplier
                        priced_custom_targets[target] += multiplier
                    else:
                        flash_missing[shape] += multiplier
            continue
        multiplier = line_multipliers.get(line_number, 0)
        if multiplier == 0:
            continue
        arguments = right[operation.end():].split(")", 1)[0]
        operands = list(dict.fromkeys(
            HLO_OPERAND.findall(arguments)
        ))
        operand_bytes = []
        for operand in operands:
            if operand in definitions:
                operand_bytes.append(definitions[operand])
            else:
                missing_operands += 1
                operand_bytes.append(0)
        called = re.search(r"\bcalls=%([^,}\s]+)", line)
        called_computation = (
            computations.get(called.group(1)) if called else None
        )
        if called_computation and any(
            f'custom_call_target="{target}"' in called_computation
            for target in library_custom_targets
        ):
            # A kCustom fusion is a wrapper around the selected library
            # kernel, not an additional generic GPU kernel.  Its complete
            # launch/runtime is already supplied by the autotune model.
            delegated_fusion_calls += multiplier
            fusion_semantic_adjustments[
                "library_custom_call_fusions"
            ] += multiplier
            continue
        if called_computation and "s8[" in called_computation and re.search(r"\bdot\(", called_computation):
            deduplicated = re.search(r'deduplicated_name="([^"]+)"', line)
            shape = _hlo_result_dimensions(line)
            duration = triton_times.get((name.lstrip("%"), shape))
            if duration is None and deduplicated:
                duration = triton_times.get((deduplicated[1], shape))
            if duration is not None and '"kind":"__triton' in line:
                triton_fused_int8_calls += multiplier
                triton_fused_int8_ns += multiplier * duration
                continue
            fused_int8_matmul_calls += multiplier
        traffic = sum(operand_bytes) + result_bytes
        adjustment = None
        if called_computation:
            traffic, adjustment = fusion_compulsory_traffic(
                called_computation, operand_bytes, result_bytes
            )
            if adjustment["address_only_dynamic_slice"]:
                fusion_semantic_adjustments[
                    "address_only_dynamic_slice_fusions"
                ] += multiplier
                continue
            if adjustment["dynamic_slice_parameters"]:
                fusion_semantic_adjustments["dynamic_slice_fusions"] += multiplier
            if adjustment["dynamic_update_slice_base_parameter"] is not None:
                fusion_semantic_adjustments[
                    "dynamic_update_slice_fusions"
                ] += multiplier
            if adjustment["scatter_base_parameter"] is not None:
                fusion_semantic_adjustments["scatter_fusions"] += multiplier
            for opcode, count in adjustment["limited_operations"].items():
                fusion_semantic_adjustments[
                    f"access_limited_{opcode}_operations"
                ] += multiplier * count
            fusion_semantic_adjustments[
                "reused_access_paths"
            ] += multiplier * adjustment["reused_access_paths"]
            if adjustment["conversion_rooted"]:
                fusion_conversion_bytes += multiplier * traffic
        fusion_calls += multiplier
        fusion_bytes += multiplier * traffic
        fusion_bytes_by_computation[
            called.group(1) if called else "<unknown>"
        ] += multiplier * traffic
    fusion_launch_seconds = (
        fusion_calls * kernel_launch_nanoseconds(kernel) / 1e9
    )
    conversion_bandwidth = float(kernel.get(
        "conversion_memory_bytes_per_second",
        kernel["memory_bytes_per_second"],
    ))
    fusion_bandwidth = float(kernel.get(
        "fusion_memory_bytes_per_second",
        kernel["memory_bytes_per_second"],
    ))
    fusion_traffic_seconds = (
        fusion_conversion_bytes / conversion_bandwidth
        + (fusion_bytes - fusion_conversion_bytes)
        / fusion_bandwidth
    )
    # Host launches pipeline with work already executing on the GPU.  Across
    # the whole executable, launch throughput and device traffic are parallel
    # bottlenecks, not serial costs.
    fusion_seconds = max(fusion_launch_seconds, fusion_traffic_seconds)
    unsupported_targets = {
        target: count - priced_custom_targets[target]
        for target, count in custom_targets.items()
        if target not in library_custom_targets and count > priced_custom_targets[target]
    }
    gemm_complete = (
        autotuned_gemms["complete"]
        if autotuned_gemms is not None
        else not missing and not skipped
    )
    convolution_complete = (
        autotuned_convolutions["complete"]
        if autotuned_convolutions is not None
        else not convolution_missing and not convolution_skipped
    )
    complete = gemm_complete and convolution_complete and not unsupported_targets and not fused_int8_matmul_calls
    return {
        "gemm_calls": gemm_calls,
        "gemm_seconds": gemm_seconds,
        "gemm_calibrated_shape_seconds": calibrated_gemm_seconds,
        "gemm_autotune": autotuned_gemms,
        "gemm_missing_calibrations": missing,
        "gemm_skipped": skipped,
        "convolution_calls": convolution_calls,
        "convolution_seconds": convolution_seconds,
        "convolution_calibrated_shape_seconds": calibrated_convolution_seconds,
        "convolution_autotune": autotuned_convolutions,
        "convolution_shapes": convolution_shapes,
        "convolution_missing_calibrations": convolution_missing,
        "convolution_skipped": convolution_skipped,
        "fusion_calls": fusion_calls,
        "fusion_library_delegated_calls": delegated_fusion_calls,
        "fusion_int8_matmul_calls_without_compute_timing": fused_int8_matmul_calls,
        "fusion_int8_triton_autotune_calls": triton_fused_int8_calls,
        "fusion_int8_triton_autotune_seconds": triton_fused_int8_ns / 1e9,
        "fusion_compulsory_bytes": fusion_bytes,
        "fusion_conversion_bytes": fusion_conversion_bytes,
        "fusion_conversion_memory_bytes_per_second": conversion_bandwidth,
        "fusion_memory_bytes_per_second": fusion_bandwidth,
        "fusion_missing_operands": missing_operands,
        "fusion_semantic_adjustments": dict(fusion_semantic_adjustments),
        "fusion_largest_compulsory_traffic": [
            {"computation": name, "bytes": value}
            for name, value in fusion_bytes_by_computation.most_common(25)
        ],
        "fusion_seconds": fusion_seconds,
        "fusion_launch_seconds": fusion_launch_seconds,
        "fusion_traffic_seconds": fusion_traffic_seconds,
        "custom_call_targets": dict(custom_targets),
        "gemma_flash_attention_calls": dict(flash_calls),
        "gemma_flash_attention_missing": dict(flash_missing),
        "gemma_flash_attention_seconds": flash_ns / 1e9,
        "unsupported_custom_call_targets": unsupported_targets,
        "complete": complete,
        "total_seconds": (gemm_seconds + convolution_seconds + fusion_seconds
                          + (triton_fused_int8_ns + flash_ns) / 1e9),
        "model": (
            "calibrated_final_hlo_gemm_plus_convolution_plus_"
            "fusion_slice_aware_compulsory_traffic"
        ),
    }


def selected_pre_spmd_cost(problem_document: dict, solution: dict) -> dict:
    problem = problem_document.get("problem", problem_document)
    strategies = solution["strategies"]
    nodes, edges = problem["nodes"], problem["edges"]
    if len(strategies) != len(nodes["costs"]):
        raise ValueError("solution does not match problem")
    node = sum(costs[strategy] for costs, strategy in zip(
        nodes["costs"], strategies, strict=True
    ))
    edge = 0
    for (left, right), costs in zip(edges["nodes"], edges["costs"], strict=True):
        index = strategies[left] * len(nodes["costs"][right]) + strategies[right]
        edge += costs[index]
    return {
        "node_seconds": node / 1e9,
        "edge_seconds": edge / 1e9,
        "total_seconds": (node + edge) / 1e9,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", type=Path)
    parser.add_argument("--solution", type=Path)
    parser.add_argument(
        "--final-hlo-only", action="store_true",
        help=(
            "score the compiled executable without a pre-SPMD optimizer "
            "problem; intended for manual sharding baselines"
        ),
    )
    parser.add_argument("--hlo", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument(
        "--autotune-logs", type=Path,
        help="XLA xla_gpu_dump_autotune_logs_to textproto",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.final_hlo_only:
        if args.problem is not None or args.solution is not None:
            parser.error("--final-hlo-only cannot be combined with --problem/--solution")
        pre = None
    else:
        if args.problem is None or args.solution is None:
            parser.error("--problem and --solution are required unless --final-hlo-only")
        pre = selected_pre_spmd_cost(load(args.problem), load(args.solution))
    calibration = load(args.calibration)
    line_multipliers, execution = computation_multipliers(args.hlo.read_text())
    post = collective_costs(args.hlo, calibration, line_multipliers)
    kernels = kernel_costs(
        args.hlo, calibration, line_multipliers, args.autotune_logs
    )
    result = {
        "schema_version": 2,
        "method": (
            "calibrated_final_hlo_kernels_plus_collectives"
            if args.final_hlo_only
            else "selected_node_cost_plus_calibrated_final_hlo_collectives"
        ),
        "uses_measured_workload_runtime": False,
        "problem": str(args.problem) if args.problem else None,
        "solution": str(args.solution) if args.solution else None,
        "hlo": str(args.hlo),
        "calibration": str(args.calibration),
        "autotune_logs": str(args.autotune_logs) if args.autotune_logs else None,
        "post_spmd_collectives": post,
        "post_spmd_kernels": kernels,
        "execution_multiplicity": execution,
        "final_hlo_predicted_seconds": (
            kernels["total_seconds"] + post["total_seconds"]
        ),
    }
    if pre is not None:
        result["pre_spmd"] = pre
        result["predicted_seconds"] = pre["node_seconds"] + post["total_seconds"]
    if kernels["complete"] or args.final_hlo_only:
        result["recommended_prediction"] = {
            "method": "calibrated_final_hlo_kernels_plus_collectives",
            "seconds": result["final_hlo_predicted_seconds"],
        }
        if not kernels["complete"]:
            result["recommended_prediction"]["warning"] = (
                "final-HLO kernel calibration is incomplete; missing coverage "
                "is recorded in post_spmd_kernels"
            )
    else:
        result["recommended_prediction"] = {
            "method": "selected_node_cost_plus_calibrated_final_hlo_collectives",
            "seconds": result["predicted_seconds"],
            "reason": "final-HLO custom-kernel calibration is incomplete",
        }
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()

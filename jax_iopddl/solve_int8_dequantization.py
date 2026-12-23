#!/usr/bin/env python3
"""Price fused row-wise INT8 dequantization in an exported sharding problem."""

import collections
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

if __package__:
    from .analyze_postcompiled_cost import ARRAY, HLO_OPERAND
else:
    from analyze_postcompiled_cost import ARRAY, HLO_OPERAND


INSTRUCTION = re.compile(
    r"^\s*(?:ROOT )?(%[\w.-]+) = (.*?) ([a-z][a-z-]+)\(([^)]*)\)(.*)$"
)
TILING = re.compile(r"^\{devices=\[(\d+),(\d+)(,\d+)?\]")
FORBIDDEN = 10**18


def dequantization_chains(hlo):
    instructions = {}
    shapes = {}
    uses = collections.Counter()
    for line in hlo.splitlines():
        match = INSTRUCTION.match(line)
        if match is None:
            continue
        name, result, opcode, arguments, attributes = match.groups()
        operands = HLO_OPERAND.findall(arguments)
        uses.update(operands)
        instructions[name] = (opcode, operands, attributes)
        arrays = ARRAY.findall(result)
        if result.startswith("("):
            shapes.update({f"{name}#{i}": shape for i, shape in enumerate(arrays)})
        elif len(arrays) == 1:
            shapes[name] = arrays[0]

    for name, (opcode, operands, _) in instructions.items():
        dtype, dimensions = shapes.get(name, ("", ""))
        if opcode != "convert" or dtype not in {"bf16", "f16"} or dimensions.count(",") != 1:
            continue
        multiply, = operands
        if (uses[multiply] != 1 or shapes.get(multiply) != ("f32", dimensions)
                or instructions[multiply][0] != "multiply"):
            continue
        for wide, scale in (instructions[multiply][1], instructions[multiply][1][::-1]):
            if (uses[wide] != 1 or uses[scale] != 1
                    or shapes.get(wide) != ("f32", dimensions)
                    or shapes.get(scale) != ("f32", dimensions)):
                continue
            wide_op, wide_inputs, _ = instructions.get(wide, ("", (), ""))
            scale_op, scale_inputs, attributes = instructions.get(scale, ("", (), ""))
            if wide_op != "convert" or scale_op != "broadcast" or not re.search(
                    r"\bdimensions=\{0\}", attributes):
                continue
            if (shapes.get(wide_inputs[0]) == ("s8", dimensions)
                    and shapes.get(scale_inputs[0]) == ("f32", dimensions.split(",")[0])):
                yield name, multiply, wide, scale, tuple(map(int, dimensions.split(",")))
                break


def price_problem(document, hlo, bandwidth, launch_ns):
    """Keep row-scale traffic and charge the INT8 read and narrow write once."""
    if not math.isfinite(bandwidth) or bandwidth <= 0 or not math.isfinite(launch_ns) or launch_ns < 0:
        raise ValueError("dequantization pricing requires a calibrated bandwidth and launch cost")
    ref = document["reference_plan"]
    costs = document["problem"]["nodes"]["costs"]
    indices = collections.defaultdict(list)
    for index, name in enumerate(ref["instruction_names"]):
        indices["%" + name.split(" (")[0]].append(index)

    def follow_root(index):
        while ref["follow"][index] >= 0:
            index = ref["follow"][index]
        return index

    changes = []
    for root, product, wide, scale, shape in dequantization_chains(hlo):
        rows = [indices[name] for name in (root, product, wide, scale)]
        if any(len(row) != 1 for row in rows):
            continue
        terminal, multiplication, widening, broadcast = (row[0] for row in rows)
        layouts = ref["strategy_names"][terminal]
        if any(ref["strategy_names"][index] != layouts
               or follow_root(index) != follow_root(terminal)
               or any(cost != 0 for cost in costs[index])
               for index in (multiplication, widening)):
            continue
        if any(cost != 0 for cost in costs[broadcast]):
            continue
        for option, layout in enumerate(layouts):
            old_cost = costs[terminal][option]
            if not 0 < old_cost < FORBIDDEN:
                continue
            tiles = TILING.match(layout)
            if layout == "{replicated}":
                local_rows, local_columns = shape
            elif tiles and (not tiles[3] or " last_tile_dim_replicate" in layout
                            or " last_tile_dims={replicated}" in layout):
                # The trailing extent counts replicated copies, not matrix tiles.
                row_tiles, column_tiles = int(tiles[1]), int(tiles[2])
                local_rows = (shape[0] + row_tiles - 1) // row_tiles
                local_columns = (shape[1] + column_tiles - 1) // column_tiles
            else:
                continue
            elements = local_rows * local_columns
            old_kernel_ns = launch_ns + 6e9 * elements / bandwidth
            calls = round(old_cost / old_kernel_ns)
            # Only replace an isolated convert charge from the configured
            # roofline. This also recovers static loop multiplicities.
            if calls < 1 or abs(old_cost - calls * old_kernel_ns) > 1:
                continue
            fused_bytes = 3 * elements + 4 * local_rows
            new_cost = round(calls * (launch_ns + 1e9 * fused_bytes / bandwidth))
            if new_cost >= old_cost:
                continue
            costs[terminal][option] = new_cost
            ref["strategy_compute_costs"][terminal][option] = new_cost
            changes.append((terminal, option, old_cost, new_cost))
    return changes


def main():
    problem = Path(sys.argv[1])
    document = json.loads(problem.read_text())
    hlo = max((problem.parent / "xla_dump").glob("*before_auto_spmd_sharding.txt"),
              key=lambda path: path.stat().st_mtime_ns)
    bandwidth = float(os.environ["XLA_AUTO_SHARDING_MEMORY_BANDWIDTH_BYTES_PER_SECOND"])
    launch = float(os.environ["XLA_AUTO_SHARDING_KERNEL_LAUNCH_NANOSECONDS"])
    changes = price_problem(document, hlo.read_text(), bandwidth, launch)
    priced = problem.with_name("problem-int8-priced.json")
    priced.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    problem.with_name("int8-price-changes.json").write_text(json.dumps(changes) + "\n")
    return subprocess.call([os.environ["IOPDDL_INT8_SOLVER"], str(priced), *sys.argv[2:]])


if __name__ == "__main__":
    sys.exit(main())

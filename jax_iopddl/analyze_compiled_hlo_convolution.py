#!/usr/bin/env python3
"""Extract exact cuDNN convolution kinds and local shapes from compiled HLO."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from pathlib import Path


NAME = r"%[A-Za-z0-9_.-]+"
DEFINITION = re.compile(rf"^\s*(?:ROOT\s+)?(?P<name>{NAME})\s*=\s*(?P<rest>.*)$")
ARRAY = re.compile(r"[A-Za-z0-9_]+\[(?P<dims>[0-9,]*)\]")
CUSTOM_CALL = re.compile(r"custom-call\((?P<operands>[^)]*)\)")
TARGETS = {
    "__cudnn$convForward": "forward",
    "__cudnn$convBackwardInput": "backward_input",
    "__cudnn$convBackwardFilter": "backward_filter",
}


def first_array_dimensions(text: str) -> tuple[int, ...]:
    match = ARRAY.search(text)
    if not match:
        raise ValueError(f"no array shape in {text[:120]}")
    encoded = match.group("dims")
    return tuple(int(value) for value in encoded.split(",")) if encoded else ()


def extract(
    path: Path, line_multipliers: dict[int, int] | None = None
) -> tuple[Counter, list[str]]:
    shapes: dict[str, tuple[int, ...]] = {}
    rows: Counter[tuple[str, int, int, int, int, int, int, int]] = Counter()
    skipped: list[str] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        definition = DEFINITION.match(line)
        if definition:
            try:
                shapes[definition.group("name")] = first_array_dimensions(
                    definition.group("rest")
                )
            except ValueError:
                pass
        multiplier = line_multipliers.get(line_number, 0) if line_multipliers is not None else 1
        if not multiplier:
            continue
        target = next((value for key, value in TARGETS.items() if key in line), None)
        if target is None:
            continue
        try:
            call = CUSTOM_CALL.search(line)
            operands = re.findall(NAME, call.group("operands")) if call else []
            if len(operands) < 2:
                raise ValueError("fewer than two operands")
            left, right = shapes[operands[0]], shapes[operands[1]]
            result = first_array_dimensions(line.split("=", 1)[1])
            if target == "forward":
                if len(left) != 4 or len(right) != 4 or len(result) != 4:
                    raise ValueError("forward convolution is not rank four")
                batch, cin, height, width = left
                cout, filter_cin, kh, kw = right
                if cin != filter_cin:
                    raise ValueError("forward feature extents differ")
            elif target == "backward_filter":
                if len(left) != 4 or len(right) != 4 or len(result) != 4:
                    raise ValueError("backward-filter convolution is not rank four")
                batch, cin, height, width = left
                grad_batch, cout, _, _ = right
                filter_cout, filter_cin, kh, kw = result
                if batch != grad_batch or cin != filter_cin or cout != filter_cout:
                    raise ValueError("backward-filter feature extents differ")
            else:
                if len(left) != 4 or len(right) != 4 or len(result) != 4:
                    raise ValueError("backward-input convolution is not rank four")
                cout, cin, kh, kw = left
                batch, grad_cout, _, _ = right
                result_batch, result_cin, height, width = result
                if cout != grad_cout or batch != result_batch or cin != result_cin:
                    raise ValueError("backward-input feature extents differ")
            rows[(target, batch, height, width, cin, cout, kh, kw)] += multiplier
        except (KeyError, ValueError) as error:
            skipped.append(f"line {line_number}: {error}")
    return rows, skipped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("hlo", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, skipped = extract(args.hlo)
    result = {
        "schema": "compiled-hlo-convolution-shapes",
        "schema_version": 1,
        "hlo": str(args.hlo),
        "convolution_static_call_count": sum(rows.values()),
        "distinct_shape_count": len(rows),
        "shapes": [
            {
                "kind": key[0],
                "batch": key[1],
                "height": key[2],
                "width": key[3],
                "input_channels": key[4],
                "output_channels": key[5],
                "kernel_height": key[6],
                "kernel_width": key[7],
                "static_call_count": count,
            }
            for key, count in sorted(rows.items(), key=lambda item: (-item[1], item[0]))
        ],
        "skipped": skipped,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

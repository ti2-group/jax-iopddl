"""Generate optional equality constraints from untied XLA artifacts.

Adapted from Ara's crosscut-repeat experiment. No model-specific node IDs,
cost adjustments or changes to the underlying strategy domains.
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import re

REF = re.compile(r"%([A-Za-z0-9_.-]+)(?:#(\d+))?")
DEF = re.compile(r"^\s*(?:ROOT\s+)?%([A-Za-z0-9_.-]+) = (.*)$")
CALL = re.compile(r" ([a-z][a-z0-9_-]*)\(([^()]*)\)")


def parse_hlo(path):
    ops = {}
    computation = None
    params = defaultdict(dict)
    callers = {}
    for line in path.read_text().splitlines():
        if line.startswith("ENTRY %") or (line.startswith("%") and " {" in line):
            m = REF.search(line)
            computation = m[1] if m else None
        m = DEF.match(line)
        if not m:
            continue
        name, rhs = m.groups()
        call = CALL.search(" " + rhs)
        if not call:
            continue
        opcode, args = call.groups()
        pos = call.start() - 1
        rec = dict(
            name=name,
            shape=rhs[: max(0, pos)].strip(),
            opcode=opcode,
            operands=[(a, int(b) if b else None) for a, b in REF.findall(args)],
            rhs=rhs,
            computation=computation,
        )
        op_name = re.search(r'op_name="([^"]*)"', rhs)
        rec["op_name"] = op_name[1] if op_name else ""
        frame = re.search(r"stack_frame_id=(\d+)", rhs)
        rec["stack_frame_id"] = int(frame[1]) if frame else None
        rec["attrs"] = re.sub(
            r"%[\w.-]+(?:#\d+)?", "REF", rhs[call.end() - 1 :].split("metadata=")[0]
        ).strip()
        ops[name] = rec
        if opcode == "parameter":
            params[computation][int(args)] = name
        if opcode == "while":
            body = re.search(r"body=%([\w.-]+)", rhs)
            if body and rec["operands"]:
                callers[body[1]] = rec["operands"][0]
    aliases = {}
    for comp, input_ref in callers.items():
        if 0 in params[comp]:
            aliases[params[comp][0]] = input_ref
    return ops, aliases


def clean_name(s):
    return re.sub(r" \(id: \d+\)$", "", s)


def _roles(ref, hlo, layer_pattern):
    names = list(map(clean_name, ref["instruction_names"]))
    count = Counter(names)
    ids = {name: i for i, name in enumerate(names) if count[name] == 1}
    ops, aliases = parse_hlo(hlo)
    op = ref["opcodes"]
    pattern = re.compile(layer_pattern)
    if pattern.groups != 1:
        raise ValueError("layer pattern must capture the layer number once")

    def weight_role(name):
        match = pattern.search(name)
        if not match:
            return None
        role = name[: match.start(1)] + "#" + name[match.end(1) :]
        return int(match[1]), re.sub(r"\.\d+$", "", role)

    @lru_cache(None)
    def sources(name, index=None, depth=0):
        if depth > 40:
            return None
        if index is not None:
            if name in aliases:
                a, b = aliases[name]
                if b is not None:
                    return None
                return sources(a, index, depth + 1)
            op = ops.get(name)
            if op and op["opcode"] == "tuple" and index < len(op["operands"]):
                return sources(*op["operands"][index], depth + 1)
            return None
        direct = weight_role(name)
        if direct:
            return frozenset([direct])
        op = ops.get(name)
        if not op:
            return None
        if op["opcode"] == "constant":
            return frozenset()
        if op["opcode"] not in {
            "convert",
            "multiply",
            "broadcast",
            "reshape",
            "transpose",
            "bitcast",
            "copy",
            "slice",
            "get-tuple-element",
        }:
            return None
        if op["opcode"] == "get-tuple-element":
            ix = re.search(r"index=(\d+)", op["rhs"])
            if ix and op["operands"]:
                return sources(op["operands"][0][0], int(ix[1]), depth + 1)
        result = set()
        for ref in op["operands"]:
            found = sources(*ref, depth + 1)
            if found is None:
                return None
            result.update(found)
        return frozenset(result)

    families = defaultdict(list)
    for i, name in enumerate(names):
        h = ops.get(name)
        if not h or h["opcode"] != "dot" or len(h["operands"]) != 2:
            continue
        found = sources(*h["operands"][1])
        if found and len({layer for layer, _ in found}) == 1:
            role = tuple(sorted(role for _, role in found))
            families[role, h["op_name"], h["shape"]].append((next(iter(found))[0], i))
    # Identify repeat positions along unambiguous HLO paths from weight/dot anchors.
    # No traversal through tuple boundaries, constants, shared high-fanout values or globals.
    tags = {}
    sig = {}
    links = defaultdict(list)
    for name, i in ids.items():
        h = ops.get(name)
        if (
            not h
            or op[i] != h["opcode"]
            or op[i] in ("constant", "tuple", "while", "get-tuple-element")
        ):
            continue
        phase = re.sub(r"^([\w-]+)\.\d+$", r"\1", h["op_name"])
        if op[i] == "parameter":
            z = weight_role(name)
            if z is None:
                continue
            layer, phase = z
            tags[i] = (layer, "weight/" + phase)
        sig[i] = (
            h["opcode"],
            h["shape"],
            phase,
            h["stack_frame_id"],
            h["attrs"],
            tuple(ops.get(a, {}).get("opcode") for a, _ in h["operands"]),
        )
    for family, members in families.items():
        if len(members) > 1 and len({layer for layer, _ in members}) == len(members):
            for layer, i in members:
                if i in sig:
                    tags[i] = (layer, "dot/" + repr(family))
    for i in sig:
        for pos, (a, k) in enumerate(ops[names[i]]["operands"]):
            j = ids.get(a)
            if k is None and j in sig:
                links[i].append(("in", pos, j))
                links[j].append(("out", pos, i))

    def fingerprint(x):
        return hashlib.sha256(repr(x).encode()).hexdigest()[:20]

    front = set(tags)
    blocked = set()
    while front:
        proposed = defaultdict(set)
        for i in sorted(front):
            layer, path = tags[i]
            branches = defaultdict(list)
            for direction, pos, j in links[i]:
                branches[direction, pos, sig[j]].append(j)
            for (direction, pos, s), dest in branches.items():
                if len(dest) != 1:
                    continue
                j = dest[0]
                if j in tags or j in blocked or len(links[j]) > 14:
                    continue
                proposed[j].add(
                    (layer, path + "/" + direction + str(pos) + "-" + fingerprint(s))
                )
        front = set()
        for j, paths in proposed.items():
            if len({layer for layer, _ in paths}) != 1:
                blocked.add(j)
                continue
            tags[j] = min(paths)
            front.add(j)
    return {i: (layer, (path, sig[i])) for i, (layer, path) in tags.items()}


def _domains(ref):
    return [
        tuple(
            (name, re.sub(r"src=\d+:", "src=INPUT:", layout))
            for name, layout in zip(names, layouts, strict=True)
        )
        for names, layouts in zip(
            ref["strategy_names"], ref["strategy_input_shardings"], strict=True
        )
    ]


def match(doc, roles, *, mode="exact", period=2):
    """Match leaders by (layer, hashable role), layout and optional prices."""
    if mode not in ("exact", "relaxed") or period < 1:
        raise ValueError("expected exact or relaxed and a positive layer period")
    ref = doc["reference_plan"]
    nodes, edges = doc["problem"]["nodes"], doc["problem"]["edges"]
    keys = _domains(ref)
    sizes = list(map(len, nodes["costs"]))
    if list(map(len, keys)) != sizes:
        raise ValueError("incomplete strategy metadata")
    incident = defaultdict(list)
    if mode == "exact":
        for (u, v), costs in zip(edges["nodes"], edges["costs"], strict=True):
            if len(costs) != sizes[u] * sizes[v]:
                raise ValueError("invalid edge cost dimensions")
            incident[u].append((False, v, costs))
            incident[v].append((True, u, costs))

    def prices(i):
        if mode == "relaxed":
            return None
        rows = []
        for incoming, peer, table in incident[i]:
            order = sorted(range(sizes[peer]), key=keys[peer].__getitem__)
            aligned = tuple(
                table[y * sizes[i] + x if incoming else x * sizes[peer] + y]
                for x in range(sizes[i])
                for y in order
            )
            rows.append(
                (incoming, ref["opcodes"][peer], tuple(sorted(keys[peer])), aligned)
            )
        return tuple(nodes["costs"][i]), tuple(sorted(rows))

    groups = defaultdict(list)
    for i, (layer, role) in roles.items():
        if ref["follow"][i] >= 0 or sizes[i] < 2 or len(set(keys[i])) != sizes[i]:
            continue
        groups[role, ref["opcodes"][i], layer % period, keys[i], prices(i)].append(
            (layer, i)
        )
    links = []
    for group in groups.values():
        if len(group) < 2 or len(set(layer for layer, _ in group)) != len(group):
            continue
        (_, anchor), *others = sorted(group)
        links.extend((anchor, i) for _, i in others)
    return sorted(links)


def write_crosscuts(problem, output, links):
    """Bind the stars to an exact raw compiler export, including all prices."""
    original = Path(problem).read_bytes()
    if not links or original.count(b"\n") != 1 or not original.endswith(b"\n"):
        raise ValueError("need nonempty links and an original XLA problem.json")
    with Path(output).open("xb") as f:
        f.write(original)
        f.write(f"{len(links)}\n".encode())
        for a, b in links:
            f.write(f"{a} {b}\n".encode())


def _apply(doc, links):
    """Add ordinary contest edges. Each occurrence keeps its original lifetime."""
    problem, ref = doc["problem"], doc["reference_plan"]
    edges = problem["edges"]
    if set(edges) != {"nodes", "costs"}:
        raise ValueError("automatic crosscuts require the node-only compiler export")
    follow = ref["follow"]
    for a, b in links:
        n = len(problem["nodes"]["costs"][a])
        edges["nodes"].append([a, b])
        edges["costs"].append(
            [0 if i == j else 10**18 for i in range(n) for j in range(n)]
        )
        follow[b] = a
    # The original follower array is flat and each new star joins leaders.
    for i, parent in enumerate(follow):
        if parent >= 0 and follow[parent] >= 0:
            follow[i] = follow[parent]
    initial = ref.get("initial_solution")
    if initial is not None and any(initial[a] != initial[b] for a, b in links):
        del ref["initial_solution"]


def solve():
    """Optimizer bridge. Match the current compile and run one external solve."""
    source = Path(sys.argv[1])
    directory = source.parent
    mode = os.environ["IOPDDL_CROSSCUT_MODE"]
    doc = json.loads(source.read_bytes())
    (hlo,) = (directory / "xla_dump").glob("*before_auto_spmd_sharding.txt")
    roles = _roles(
        doc["reference_plan"], hlo, r"(?:^|[_.])(?:layers?|blocks?)[_.]+(\d+)[_.]"
    )
    links = match(
        doc,
        roles,
        mode="relaxed" if mode == "combined" else mode,
        period=1 if mode == "combined" else 2,
    )
    _apply(doc, links)
    (directory / "crosscuts.json").write_text(json.dumps(dict(mode=mode, links=links)))
    tied = directory / "problem-crosscuts.json"
    tied.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    args = sys.argv[2:]
    result = subprocess.run([os.environ["IOPDDL_CROSSCUT_SOLVER"], str(tied), *args])
    if result.returncode:
        return result.returncode
    output = Path(args[args.index("--solution-out") + 1])
    solution = json.loads(output.read_bytes())
    if solution.get("status") == "feasible":
        choices = solution["strategies"]
        if any(choices[a] != choices[b] for a, b in links):
            raise ValueError("solver violated an automatic crosscut")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path)
    parser.add_argument("before_auto_hlo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("exact", "relaxed"), default="exact")
    parser.add_argument(
        "--period", type=int, default=2, help="Use 1 to match across layer parity"
    )
    parser.add_argument("--layer-pattern", default=r"model_layers_(\d+)_")
    args = parser.parse_args()
    doc = json.loads(args.problem.read_bytes())
    roles = _roles(doc["reference_plan"], args.before_auto_hlo, args.layer_pattern)
    links = match(doc, roles, mode=args.mode, period=args.period)
    write_crosscuts(args.problem, args.output, links)
    print(f"{len(links)} crosscuts ({args.mode}, period {args.period})")


if __name__ == "__main__":
    main()

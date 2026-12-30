"""Check the installed command line and exact JSON solution output."""
import json
import re
from pathlib import Path
import subprocess
import sys
import tempfile


if __name__ == "__main__":
    binary = sys.argv[1]
    example = Path(__file__).resolve().parents[1] / "example.json"
    with tempfile.TemporaryDirectory() as temp:
        for label, args in (
            ("node", []), ("node", ["-w", "nodes"]), ("global", ["-w", "global"]),
            ("bundle", ["-m", "bundle"]),
        ):
            output = Path(temp) / (label + ".json")
            output.unlink(missing_ok=True)
            run = subprocess.run(
                [binary, example, "2", "-j", "1", "-t", "1", "-s", "43", *args,
                 "--solution-out", output], check=True, stdout=subprocess.PIPE,
                text=True, timeout=20,
            )
            assert f"method={label} " in run.stdout, run.stdout
            assert "# Solver time:" not in run.stdout
            solution = json.loads(output.read_text())
            assert solution["status"] in ("feasible", "optimal")
            assert int(solution["objective"]) == 445, solution
            assert solution["seed"] == 43
        # Avoid the small-instance exact shortcut. The fixed extra nodes
        # have no cost or usage, and the unconstrained optimum is 415.
        graph = json.loads(example.read_text())
        nodes = graph["problem"]["nodes"]
        for key, value in (("costs", [0]), ("usages", [0]), ("intervals", [0, 1])):
            nodes[key].extend([value] * (2000 - len(nodes[key])))
        graph["problem"]["usage_limit"] = 100000
        fixture = Path(temp) / "trace.json"
        fixture.write_text(json.dumps(graph))
        log = subprocess.check_output(
            [binary, fixture, "3", "-j", "2", "-s", "43", "-t", "12", "--trace-greedy"],
            text=True, timeout=20,
        )
        events = re.findall(
            r"^# Solver time:([0-9.]+), Greedy time: ([0-9.]+), before greedy: (\d+), "
            r"after greedy: (\d+) in iteration: (\d+) after: ([0-9.]+) s$", log, re.M,
        )
        assert events and len(events) == log.count("# Solver time:"), log[-1500:]
        for solve, greedy, before, after, iteration, elapsed in events:
            assert int(before) >= int(after) >= 415
            assert int(iteration) > 0 and min(float(solve), float(greedy)) >= 0
            assert float(elapsed) + 1e-6 >= float(solve) + float(greedy)
        assert any(int(event[3]) == 415 for event in events)
        for args in (["-w"], ["-w", "typo"], ["-m", "bundle", "-w", "global"]):
            run = subprocess.run([binary, example, "1", *args], capture_output=True, timeout=5)
            assert run.returncode != 0 and b"Error:" in run.stderr, args

#!/usr/bin/env python3

import json
import pathlib
import subprocess
import sys
import tempfile


def run(binary: pathlib.Path, problem: pathlib.Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="iopddl-protocol-") as directory:
        solution = pathlib.Path(directory) / "solution.json"
        completed = subprocess.run(
            [
                str(binary),
                str(problem),
                "2",
                "-j",
                "1",
                "-t",
                "1",
                "-q",
                "--solution-out",
                str(solution),
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=15,
        )
        if completed.returncode != 0:
            raise AssertionError(
                f"solver exited with {completed.returncode}:\n{completed.stdout}"
            )
        if not solution.exists():
            raise AssertionError(f"solver did not create {solution}:\n{completed.stdout}")
        return json.loads(solution.read_text(encoding="utf-8"))


def main() -> None:
    binary = pathlib.Path(sys.argv[1]).resolve()
    data = pathlib.Path(sys.argv[2]).resolve()

    example = run(binary, data.parent.parent / "example.json")
    assert example["schema_version"] == 2
    assert example["status"] == "feasible"
    assert isinstance(example["objective"], str)
    assert len(example["strategies"]) == 5
    assert example["seed"] == 1
    assert example["num_forks"] == 1
    assert example["usage_intervals"] == 7
    assert example["wcsp_timeout_seconds"] == 1
    assert example["total_timeout_seconds"] == 2.0

    hard = run(binary, data / "hard_constraint.json")
    assert hard["status"] == "feasible"
    assert hard["objective"] == "0", hard
    assert hard["strategies"] in ([0, 1], [1, 0]), hard

    edge_memory = run(binary, data / "edge_memory_constraint.json")
    assert edge_memory["status"] == "feasible"
    assert edge_memory["strategies"] in ([0, 1], [1, 0]), edge_memory
    assert edge_memory["max_usage"] == 0, edge_memory

    compiler_incumbent = run(binary, data / "compiler_incumbent.json")
    assert compiler_incumbent["status"] == "feasible"
    assert compiler_incumbent["objective"] == "0", compiler_incumbent
    assert compiler_incumbent["strategies"] == [0, 1], compiler_incumbent


if __name__ == "__main__":
    main()

"""Check the installed command line and exact JSON solution output."""
import json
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
            solution = json.loads(output.read_text())
            assert solution["status"] in ("feasible", "optimal")
            assert int(solution["objective"]) == 445, solution
            assert solution["seed"] == 43
        for args in (["-w"], ["-w", "typo"], ["-m", "bundle", "-w", "global"]):
            run = subprocess.run([binary, example, "1", *args], capture_output=True, timeout=5)
            assert run.returncode != 0 and b"Error:" in run.stderr, args

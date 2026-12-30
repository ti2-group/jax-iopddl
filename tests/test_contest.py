"""Probe the installed CPU executable without importing JAX or CUDA."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


class ContestWheelTest(unittest.TestCase):
    def test_native(self):
        fixture = Path(__file__).resolve().parents[1] / "example.json"
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace"
            env = dict(os.environ, IOPDDL_ENCODING="native", IOPDDL_SEED="43",
                       IOPDDL_TRACE_OUT=str(trace), IOPDDL_TRACE_ORIGIN=str(time.monotonic()))
            run = subprocess.run(["jax-iopddl-contest", fixture, "5"], env=env, cwd=tmp,
                                 check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 timeout=30, text=True)
            self.assertRegex(run.stdout, r"(?m)^OR_TOOLS 9\.12\.")
            self.assertRegex(run.stdout, r"Starting CP-SAT solver v9\.12\.")
            self.assertIn("random_seed: 43", run.stdout)
            self.assertIn("num_workers: 8", run.stdout)
            lines = run.stdout.splitlines()
            result, = [json.loads(line[7:]) for line in lines if line.startswith("RESULT ")]
            self.assertEqual(result["status"], "OPTIMAL")
            events = [line.split(" ", 1) for line in trace.read_text().splitlines()]
            self.assertTrue(events)
            self.assertTrue(all(float(t) >= 0 for t, _ in events))
            self.assertIn(result["strategy"], [json.loads(plan) for _, plan in events])


if __name__ == "__main__":
    unittest.main()

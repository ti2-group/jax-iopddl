"""Portable sharding inputs, calibration migration and packaged native runner."""

import json
from pathlib import Path
import tempfile
import unittest

import jax_iopddl as io


# Two two-strategy nodes with an overlapping lifetime and a 10-byte cap.
# Their communication costs are zero and the cheaper strategies both use 6 bytes.
GRAPH = {
    "problem": {
        "nodes": {"costs": [[4, 1], [5, 2]], "usages": [[2, 6], [2, 6]],
                  "intervals": [[0, 1], [0, 1]]},
        "edges": {"nodes": [], "costs": []}, "usage_limit": 10,
    }
}


def fixture_request():
    # Keep the fixture readable as protobuf wire fields, without a Python
    # protobuf dependency for the runtime package.
    import struct

    def msg(field, body):
        return bytes([(field << 3) | 2, len(body)]) + body

    def table(field, values):
        return msg(field, msg(1, struct.pack("<dd", *values)))

    prefix = bytes.fromhex("0802100a1a0202022214ffffffffffffffffff01ffffffffffffffffff01")
    return (prefix + table(8, [4, 1]) + table(8, [5, 2]) + table(9, [0, 0])
            + table(9, [0, 0]) + table(10, [2, 6]) + table(10, [2, 6])
            + bytes.fromhex("a20200a20200"))


class StagedTests(unittest.TestCase):
    def test_calibration_without_cuda(self):
        target = io.CudaTarget((2,), "gpu_device_info {}", 100, "Fixture GPU")
        prices = {"XLA_AUTO_SHARDING_COST_MODEL": "calibrated",
                  "XLA_AUTO_SHARDING_MESH_ALPHA": "2"}
        model = io.CostModel.from_compiler_prices(target, prices)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "calibration.json"
            model.save(path)
            optimizer = io.Optimizer(cost_model=io.CostModel.load(path))
            self.assertEqual(optimizer.mesh, (2,))
            self.assertEqual(optimizer.target, target)
            self.assertEqual(optimizer.cost_model.environment(), prices)
            with self.assertRaises(io.CostModelMismatchError):
                io.Optimizer(mesh=(1, 2), cost_model=model)
        self.assertIsNone(io.Optimizer(target=target, cost_model=None).cost_model)

    def test_problem_round_trip_and_checksum(self):
        problem = io.ShardingProblem(json.dumps(GRAPH).encode(), fixture_request(), (2,))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "problem"
            problem.save(path)
            self.assertEqual(io.ShardingProblem.load(path), problem)
            (path / "request.pb").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                io.ShardingProblem.load(path)

    def test_native_request_checkpoint(self):
        try:
            import jaxlib
        except ImportError:
            self.skipTest("jaxlib is not installed")
        runner = Path(jaxlib.__file__).with_name("iopddl_request_runner")
        if not runner.is_file():
            self.skipTest("the jaxlib wheel with the runner is not installed")
        problem = io.ShardingProblem(json.dumps(GRAPH).encode(), fixture_request(), (2,))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            result = problem.solve(solver="xla_request", seed=10, workers=8, timeout=5,
                                   checkpoints=(1, 5), log_dir=path / "journal")
            self.assertTrue(result.proven_optimal)
            self.assertLess(result.first_feasible, 5)
            self.assertEqual(result.checkpoints[5].assignment.objective, 6)
            self.assertEqual(result.returned.assignment.strategies, (1, 0))
            self.assertIn("random_seed: 10", (path / "journal/solve.log").read_text())
            result.save(path / "result.json")
            self.assertEqual(io.ShardingResult.load(path / "result.json"), result)


if __name__ == "__main__":
    unittest.main()

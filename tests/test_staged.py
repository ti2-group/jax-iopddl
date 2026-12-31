"""Portable sharding inputs, calibration migration and packaged native runner."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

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
        target = io.CudaTarget((2,), "gpu_device_info { device_memory_size: 50899386368 }",
                               100, "Fixture GPU")
        prices = {"XLA_AUTO_SHARDING_COST_MODEL": "calibrated",
                  "XLA_AUTO_SHARDING_MESH_ALPHA": "2",
                  "XLA_AUTO_SHARDING_DOT_THROUGHPUT_TABLE": "32,32,32,1,2,12.5"}
        model = io.CostModel.from_compiler_prices(target, prices)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "calibration.json"
            model.save(path)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["target"]["config"]["gpu_device_info"]["device_memory_size"],
                             50899386368)
            self.assertEqual(saved["compiler_prices"]["XLA_AUTO_SHARDING_MESH_ALPHA"], [2])
            self.assertEqual(saved["compiler_prices"]["XLA_AUTO_SHARDING_DOT_THROUGHPUT_TABLE"],
                             [[32, 32, 32, 1, 2, 12.5]])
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

    def test_optimizer_compile_uses_packaged_cp_sat(self):
        target = io.CudaTarget((2,), "gpu_device_info {}", 100, "Fixture GPU")
        optimizer = io.Optimizer(target=target, cost_model=None, solver="cp_sat",
                                 seed=10, timeout=3600, refine="never")
        assignment = io.Assignment((1, 0), "fixture", 6, 8, (2,))
        best = io.Checkpoint(1.0, assignment)
        returned = io.Checkpoint(3600.1, assignment)
        result = io.ShardingResult("MPSOLVER_FEASIBLE", 3600.1, 1.0, {3600: best}, returned)
        problem = Mock()
        problem.solve.return_value = result
        coverage = io.Coverage(0, 0, 0, (), (), (), 0, ())
        replay = io.Plan(None, None, coverage, io.SolverResult("feasible", 6, None, None, False),
                         8, 8, 0, assignment=assignment)

        def step(x):
            return x

        with (patch.object(optimizer, "_init_live"),
              patch.object(optimizer, "export", return_value=problem) as export,
              patch.object(optimizer, "_replay", return_value=replay) as run_replay):
            plan = optimizer.compile(step, "input")

        export.assert_called_once_with(step, "input")
        problem.solve.assert_called_once()
        settings = problem.solve.call_args.kwargs
        self.assertEqual(settings["solver"], "cp_sat")
        self.assertEqual(settings["seed"], 10)
        self.assertEqual(settings["timeout"], 3600)
        self.assertIs(run_replay.call_args.args[3], assignment)
        self.assertEqual(plan.solver.elapsed, 3600.1)
        self.assertEqual(plan.solver.time_to_best, 1.0)
        self.assertIs(plan.assignment, assignment)

    def test_cp_sat_checkpoint(self):
        try:
            import jaxlib
        except ImportError:
            self.skipTest("jaxlib is not installed")
        runner = Path(jaxlib.__file__).with_name("iopddl_request_runner")
        if not runner.is_file():
            self.skipTest("the jaxlib wheel with the runner is not installed")
        problem = io.ShardingProblem(json.dumps(GRAPH).encode(), fixture_request(), (2,),
                                     objective_offset=2)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            problem.save(path / "problem")
            problem = io.ShardingProblem.load(path / "problem")
            result = problem.solve(solver="cp_sat", seed=10, workers=8, timeout=5,
                                   checkpoints=(1, 5), log_dir=path / "journal")
            self.assertTrue(result.proven_optimal)
            self.assertLess(result.first_feasible, 5)
            self.assertEqual(result.checkpoints[5].assignment.objective, 6)
            self.assertEqual(result.checkpoints[5].assignment.reported_objective, 4)
            self.assertEqual(result.returned.assignment.objective_offset, 2)
            self.assertEqual(result.returned.assignment.strategies, (1, 0))
            self.assertIn("random_seed: 10", (path / "journal/solve.log").read_text())
            result.save(path / "result.json")
            self.assertEqual(io.ShardingResult.load(path / "result.json"), result)


if __name__ == "__main__":
    unittest.main()

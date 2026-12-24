"""CPU checks for the installed package and the calibration cache."""

import json
import os
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import jax_iopddl as io
from jax_iopddl.refinement import merge
from jax_iopddl.model import _path, _runtime_defaults


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.hardware = dict(mesh=[2], driver="test", gpus=[["test", "8.6", 0]])
        self.row = dict(
            m=64, n=128, k=256, dtype="bfloat16", effective_flop_per_second=1e12
        )
        self.model = io.CostModel.from_profile(
            dict(
                schema="jax-shardy-device-calibration",
                schema_version=3,
                cost_unit="nanoseconds",
                hardware=self.hardware,
                mesh_shape=[2],
                xla_mesh_alpha=[10],
                xla_mesh_beta=[0.1],
                kernel=dict(
                    flop_per_second=1e12,
                    memory_bytes_per_second=1e11,
                    launch_nanoseconds=400,
                    gemm_samples=[self.row],
                ),
            )
        )

    def test_node_memory_with_legacy_plugins(self):
        optimizer = SimpleNamespace(
            mesh=(2,), jax_mesh=SimpleNamespace(devices=SimpleNamespace(
                flat=[SimpleNamespace(id=i) for i in range(2)])),
            crosscuts=False, crosscut_file=None, fused_int8=False, timeout=60, forks=8, seed=8,
            memory_budget=1024, _config={},
        )
        with patch("jax_iopddl.optimizer._solver_binary", return_value="/solver"):
            for solver in ("iopddl", "cp_sat"):
                optimizer.solver = solver
                options = io.Optimizer._options(optimizer, self.model, Path("/dump"))
                env = json.loads(options["iopddl_request"])
                self.assertEqual(env["XLA_AUTO_SHARDING_MODEL_RESHARDING_MEMORY"], "0")
                self.assertEqual(env["XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES"], "1024")

    def test_crosscut_options(self):
        for invalid in ("typo", 1, None):
            with self.assertRaisesRegex(ValueError, "crosscuts"):
                io.Optimizer((2,), crosscuts=invalid)
        with self.assertRaisesRegex(ValueError, "crosscut_file"):
            io.Optimizer((2,), crosscuts=True, crosscut_file="other")
        optimizer = SimpleNamespace(
            mesh=(2,), jax_mesh=SimpleNamespace(devices=SimpleNamespace(
                flat=[SimpleNamespace(id=i) for i in range(2)])),
            crosscuts="relaxed", crosscut_file=None, fused_int8=True,
            solver="cp_sat", timeout=60, forks=8, seed=8, memory_budget=1024, _config={},
        )
        with patch("jax_iopddl.optimizer._solver_binary", side_effect=lambda name: name):
            env = json.loads(io.Optimizer._options(optimizer, self.model, Path("/dump"))["iopddl_request"])
        self.assertEqual(env["XLA_IOPDDL_SOLVER_PATH"], "jax-iopddl-int8")
        self.assertEqual(env["IOPDDL_INT8_SOLVER"], "jax-iopddl-crosscut-solver")
        self.assertEqual(env["IOPDDL_CROSSCUT_MODE"], "relaxed")
        self.assertEqual(env["IOPDDL_CROSSCUT_SOLVER"], "cp_sat")

    def test_auto_cache(self):
        with (
            tempfile.TemporaryDirectory() as work,
            patch("jax_iopddl.model.hardware", return_value=self.hardware),
            patch("jax_iopddl.model._probe", return_value=self.model) as probe,
        ):
            first = io.calibrate((2,), cache_dir=work, force=False)
            new = merge(first, [dict(self.row, m=128)])
            new.save(_path(self.hardware, work))
            self.assertEqual(io.calibrate((2,), cache_dir=work, force=False), new)
            probe.assert_called_once()
            self.assertEqual(len(first.profile["kernel"]["gemm_samples"]), 1)
            self.assertIn(
                "128,128,256",
                new.environment()["XLA_AUTO_SHARDING_DOT_THROUGHPUT_TABLE"],
            )
            self.assertNotEqual(
                _path(self.hardware, work),
                _path(dict(self.hardware, driver="new"), work),
            )

    def test_validation(self):
        with self.assertRaises(io.CostModelMismatchError):
            io.Optimizer((1, 2), cost_model=self.model)
        with self.assertRaises(io.CostModelMismatchError):
            self.model.validate(dict(self.hardware, driver="new"))
        with self.assertRaises(ValueError):
            io.Optimizer((2,), refine="maybe")
        with self.assertRaises(ValueError):
            io.calibrate((2,), iterations=0)
        with self.assertRaises(ValueError):
            io.Optimizer((2,), solver="cp_sat", timeout=301)
        self.assertEqual(io.GiB(1.5), 1610612736)

    @patch.dict(os.environ, {}, clear=True)
    def test_legacy_driver(self):
        volta = [SimpleNamespace(device_kind="Tesla V100-SXM2-16GB")]
        ampere = [SimpleNamespace(device_kind="NVIDIA A100")]
        inventory = ["0, Tesla V100-SXM2-16GB, 16384, 550.54.14, 7.0"]
        self.assertEqual(_runtime_defaults(ampere, inventory), {})
        self.assertEqual(
            _runtime_defaults(volta, [inventory[0].replace("550.", "595.")]), {}
        )
        self.assertNotIn("NCCL_CUMEM_ENABLE", os.environ)
        config = _runtime_defaults(volta, inventory)
        self.assertTrue(config["legacy_cuda"]["disable_command_buffers"])
        self.assertEqual(os.environ["NCCL_CUMEM_ENABLE"], "0")
        os.environ["NCCL_CUMEM_ENABLE"] = "1"
        os.environ["XLA_FLAGS"] = "--xla_gpu_enable_command_buffer=FUSION"
        custom = _runtime_defaults(volta, inventory)["legacy_cuda"]
        self.assertEqual(custom["NCCL_CUMEM_ENABLE"], "1")
        self.assertNotIn("disable_command_buffers", custom)

    def test_collective_batch_default_and_override(self):
        for shape, legacy, requested, expected in [
            ((2, 4), True, None, 2),
            ((2, 4), True, 8, 8),
            ((2, 2), True, None, 64),
            ((2, 4), False, None, 64),
        ]:
            config = dict(self.hardware, mesh=list(shape))
            if legacy:
                config["legacy_cuda"] = {"NCCL_CUMEM_ENABLE": "0"}
            with (
                tempfile.TemporaryDirectory() as work,
                patch("jax_iopddl.model.hardware", return_value=config),
                patch("jax_iopddl.model._probe", return_value=self.model) as probe,
            ):
                io.calibrate(shape, cache_dir=work, timing_batch=requested)
                self.assertEqual(probe.call_args.args[1:4], (5, 20, expected))

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "cost.json"
            self.model.save(path)
            self.assertEqual(io.CostModel.load(path), self.model)
            self.assertAlmostEqual(
                io.BenchmarkResult((1.0, 2.0, 3.0), 2.5).prediction_error, 0.25
            )


if __name__ == "__main__":
    unittest.main()

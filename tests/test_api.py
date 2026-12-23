"""CPU checks for the installed package and the calibration cache."""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import jax_iopddl as io
from jax_iopddl.refinement import merge
from jax_iopddl.model import _path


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

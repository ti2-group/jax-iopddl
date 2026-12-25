"""Hardware-calibrated automatic sharding for the matching JAX IOPDDL release."""

from .model import CostModel, CostModelMismatchError, CostModelWarning, calibrate
from .optimizer import BenchmarkResult, GiB, Optimizer, Plan, SolverResult
from .refinement import Coverage
from .staged import Assignment, Checkpoint, ShardingProblem, ShardingResult
from .target import CudaTarget

__all__ = [
    "Assignment",
    "BenchmarkResult",
    "Checkpoint",
    "CudaTarget",
    "CostModel",
    "CostModelMismatchError",
    "CostModelWarning",
    "Coverage",
    "GiB",
    "Optimizer",
    "Plan",
    "ShardingProblem",
    "ShardingResult",
    "SolverResult",
    "calibrate",
]

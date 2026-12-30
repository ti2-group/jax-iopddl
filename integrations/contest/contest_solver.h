#ifndef JAX_IOPDDL_CONTEST_SOLVER_H_
#define JAX_IOPDDL_CONTEST_SOLVER_H_

#include "xla/hlo/experimental/auto_sharding/auto_sharding_solver.h"

namespace xla::spmd {
absl::StatusOr<AutoShardingSolverOutput> FormulateAndSolveMIPFromProblem(
    const iopddl::Problem& problem, const AutoShardingSolverParams& params);
}  // namespace xla::spmd
#endif

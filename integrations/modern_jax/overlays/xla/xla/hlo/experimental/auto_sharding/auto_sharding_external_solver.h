/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_HLO_EXPERIMENTAL_AUTO_SHARDING_AUTO_SHARDING_EXTERNAL_SOLVER_H_
#define XLA_HLO_EXPERIMENTAL_AUTO_SHARDING_AUTO_SHARDING_EXTERNAL_SOLVER_H_

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding.pb.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_solver.h"
#include "xla/hlo/experimental/auto_sharding/iopddl.h"

namespace xla {
namespace spmd {

// Apply optional equality stars to the original, fully priced request.
absl::Status ApplyCrosscuts(const char* path, AutoShardingSolverRequest& request,
                           bool check_original = true);

// Solves an IOPDDL problem by invoking the schema-versioned external solver
// configured in XLA_IOPDDL_SOLVER_PATH.
absl::StatusOr<AutoShardingSolverOutput> SolveWithExternalIopddl(
    const AutoShardingSolverRequest& request,
    const iopddl::Problem& problem, const AutoShardingSolverParams& params);

// Solves with the in-process OR-Tools backend and emits the same problem and
// solution artifacts as the external backend when XLA_IOPDDL_DUMP_DIR is set.
absl::StatusOr<AutoShardingSolverOutput> SolveWithOrtoolsArtifacts(
    const AutoShardingSolverRequest& request,
    const iopddl::Problem& problem, const AutoShardingSolverParams& params);

}  // namespace spmd
}  // namespace xla

#endif  // XLA_HLO_EXPERIMENTAL_AUTO_SHARDING_AUTO_SHARDING_EXTERNAL_SOLVER_H_

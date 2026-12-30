#ifndef JAX_IOPDDL_CONTEST_OBSERVER_H_
#define JAX_IOPDDL_CONTEST_OBSERVER_H_

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "ortools/linear_solver/linear_solver.h"
#include "ortools/linear_solver/proto_solver/sat_proto_solver.h"

// Keep the observer local to the contest executable. As in the JAX request
// runner, the CP-SAT callback sees the model's original variable indices.
namespace xla::spmd {
inline operations_research::MPSolver::ResultStatus SolveContest(
    operations_research::MPSolver& solver,
    const std::vector<std::vector<operations_research::MPVariable*>>& choices) {
  namespace ops = operations_research;
  using Clock = std::chrono::steady_clock;
  const char* path = std::getenv("IOPDDL_TRACE_OUT");
  const char* origin = std::getenv("IOPDDL_TRACE_ORIGIN");
  CHECK(path && origin);
  const double start = std::stod(origin);
  std::ofstream trace(path);
  CHECK(trace.is_open());
  trace << std::fixed << std::setprecision(9);
  auto record = [&](const ops::MPSolution& solution) {
    const auto now = Clock::now().time_since_epoch();
    trace << std::chrono::duration<double>(now).count() - start << " [";
    bool first = true;
    for (const auto& row : choices) {
      int selected = -1;
      for (int j = 0; j < row.size(); ++j) {
        if (row[j] && solution.variable_value(row[j]->index()) > 0.5) {
          CHECK_EQ(selected, -1);
          selected = j;
        }
      }
      CHECK_GE(selected, 0);
      if (!first) trace << ',';
      trace << selected;
      first = false;
    }
    trace << "]" << std::endl;
    CHECK(trace.good());
  };

  std::cout << "SOLVE_START_NS " << std::chrono::duration_cast<std::chrono::nanoseconds>(
      Clock::now().time_since_epoch()).count() << std::endl;
  ops::MPModelRequest request;
  solver.ExportModelToProto(request.mutable_model());
  request.set_enable_internal_solver_output(true);
  request.set_solver_specific_parameters(
      "num_workers:8 random_seed:" + std::string(std::getenv("IOPDDL_SEED")) +
      " max_time_in_seconds:" + std::to_string(solver.time_limit() / 1000));
  const auto response = ops::SatSolveProto(std::move(request), nullptr, nullptr, record);
  if (response.status() == ops::MPSOLVER_FEASIBLE ||
      response.status() == ops::MPSOLVER_OPTIMAL) {
    CHECK(solver.LoadSolutionFromProto(response).ok());
  } else {
    CHECK(response.status() == ops::MPSOLVER_NOT_SOLVED ||
          response.status() == ops::MPSOLVER_INFEASIBLE) << response.status_str();
  }
  return static_cast<ops::MPSolver::ResultStatus>(response.status());
}
}  // namespace xla::spmd
#endif

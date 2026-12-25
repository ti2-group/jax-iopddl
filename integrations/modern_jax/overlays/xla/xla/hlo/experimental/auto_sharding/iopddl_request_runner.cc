// Runs the wheel revision's native request builder with a seeded solve journal.
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "ortools/linear_solver/linear_solver.h"
#include "ortools/linear_solver/proto_solver/sat_proto_solver.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_iopddl.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_solver.h"

namespace xla::spmd {
namespace ops = operations_research;
using StrategyVariables = std::vector<std::vector<ops::MPVariable*>>;
using Clock = std::chrono::steady_clock;
extern absl::StatusOr<AutoShardingSolverOutput> (*request_experiment_hook)(
    ops::MPSolver&, const StrategyVariables&);

namespace {
int seed;
int workers;

absl::StatusOr<AutoShardingSolverOutput> RecordSolve(
    ops::MPSolver& solver, const StrategyVariables& choices) {
  ops::MPModelRequest request;
  solver.ExportModelToProto(request.mutable_model());
  request.set_enable_internal_solver_output(true);
  request.set_solver_specific_parameters(
      "num_workers:" + std::to_string(workers) + " random_seed:" + std::to_string(seed) +
      " max_time_in_seconds:" + std::to_string(solver.time_limit() / 1000));

  std::ofstream vectors("incumbents.bin", std::ios::binary);
  std::ofstream events("events.tsv");
  if (!vectors || !events) return absl::InternalError("Cannot create journal");
  std::vector<NodeStrategyIdx> assignment(choices.size());
  std::string packed(choices.size(), '\0');
  long long index = 0;
  bool bad = false;
  const auto start = Clock::now();
  auto seconds = [&]() {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  auto record = [&](const auto& response, bool final) {
    const double elapsed = seconds();
    for (size_t i = 0; i < choices.size(); ++i) {
      int selected = -1;
      for (size_t j = 0; j < choices[i].size(); ++j) {
        if (response.variable_value(choices[i][j]->index()) <= 0.5) continue;
        if (selected >= 0) bad = true;
        selected = j;
      }
      if (selected < 0 || selected > 255) bad = true;
      if (bad) return;
      assignment[i] = selected;
      packed[i] = static_cast<char>(selected);
    }
    vectors.write(packed.data(), packed.size()).flush();
    events << index++ << '\t' << std::setprecision(17) << elapsed << '\t'
           << response.objective_value() << '\t' << final << std::endl;
    bad = !vectors || !events;
  };

  const auto response = ops::SatSolveProto(
      std::move(request), nullptr, nullptr,
      [&](const ops::MPSolution& solution) { record(solution, false); });
  const bool feasible = response.status() == ops::MPSOLVER_FEASIBLE ||
                        response.status() == ops::MPSOLVER_OPTIMAL;
  if (feasible) record(response, true);
  std::ofstream result("return.tsv");
  result << ops::MPSolverResponseStatus_Name(response.status()) << '\t'
         << std::setprecision(17) << seconds() << '\t'
         << response.best_objective_bound() << '\t'
         << response.solve_info().solve_wall_time_seconds() << '\n';
  if (!result || bad) return absl::InternalError("Invalid solution journal");
  if (!feasible) return absl::CancelledError("No feasible plan");
  return AutoShardingSolverOutput{
      assignment, response.objective_value(), response.status() == ops::MPSOLVER_OPTIMAL};
}
}  // namespace

int RunRequest(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "usage: iopddl_request_runner request.pb seed workers seconds\n";
    return 2;
  }
  AutoShardingSolverRequest request;
  std::ifstream input(argv[1], std::ios::binary);
  if (!request.ParseFromIstream(&input)) return 3;
  seed = std::stoi(argv[2]);
  workers = std::stoi(argv[3]);
  const int limit = std::stoi(argv[4]);
  if (seed < 1 || workers < 1 || limit < 1) return 4;
  request.mutable_solver_timeout()->set_solver_timeout_in_seconds(limit);
  auto params = GetParams(request);
  if (params.overbudget_coeff || params.shave_strategies || !params.s_hint.empty() ||
      params.max_departures || params.max_cost || params.minimize_departures ||
      request.enable_memory_edge_costs() || request.live_size() || request.node_groups_size()) {
    return 5;
  }
  params.num_workers = workers;
  params.deterministic_mode = false;
  params.enable_output = true;
  request_experiment_hook = RecordSolve;
  const auto start = Clock::now();
  auto result = FormulateAndSolveMIPFromSolverRequest(request, params);
  std::cerr << "Request total wall seconds "
            << std::chrono::duration<double>(Clock::now() - start).count() << '\n';
  if (!result.ok() && !absl::IsCancelled(result.status())) {
    std::cerr << result.status() << '\n';
    return 6;
  }
  return 0;
}
}  // namespace xla::spmd

int main(int argc, char** argv) { return xla::spmd::RunRequest(argc, argv); }

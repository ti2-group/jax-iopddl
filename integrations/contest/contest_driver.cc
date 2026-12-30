#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "absl/time/time.h"
#include "xla/hlo/experimental/auto_sharding/contest_solver.h"
#include "ortools/base/version.h"
#include "xla/hlo/experimental/auto_sharding/contest_json.hpp"
#include "xla/hlo/experimental/auto_sharding/iopddl.h"

namespace {
using Json = nlohmann::json;

iopddl::Problem ReadContestJson(const char* path) {
  const Json document = Json::parse(std::ifstream(path));
  const auto& input = document.at("problem");
  iopddl::Problem problem;
  problem.name = input.at("name").get<std::string>();
  if (input.contains("usage_limit")) {
    problem.usage_limit = input.at("usage_limit").get<iopddl::Usage>();
  }
  const auto& nodes = input.at("nodes");
  const auto& intervals = nodes.at("intervals");
  const auto& node_costs = nodes.at("costs");
  const auto& usages = nodes.at("usages");
  problem.nodes.reserve(intervals.size());
  for (std::size_t n = 0; n < intervals.size(); ++n) {
    auto& node = problem.nodes.emplace_back();
    node.interval = intervals.at(n).get<iopddl::Interval>();
    node.strategies.reserve(node_costs.at(n).size());
    for (std::size_t s = 0; s < node_costs.at(n).size(); ++s) {
      node.strategies.push_back({node_costs.at(n).at(s).get<iopddl::Cost>(),
                                usages.at(n).at(s).get<iopddl::Usage>()});
    }
  }
  const auto& edges = input.at("edges");
  const auto& endpoints = edges.at("nodes");
  const auto& edge_costs = edges.at("costs");
  problem.edges.reserve(endpoints.size());
  for (std::size_t e = 0; e < endpoints.size(); ++e) {
    auto& edge = problem.edges.emplace_back();
    edge.nodes = endpoints.at(e).get<iopddl::Edge::Nodes>();
    edge.strategies.reserve(edge_costs.at(e).size());
    for (const auto& cost : edge_costs.at(e)) {
      edge.strategies.push_back({cost.get<iopddl::Cost>(), 0});
    }
  }
  return problem;
}

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv) {
  if (operations_research::OrToolsMajorVersion() != 9 ||
      operations_research::OrToolsMinorVersion() != 12) return 3;
  std::cout << "OR_TOOLS " << operations_research::OrToolsVersionString() << std::endl;
  if (argc == 2 && std::string(argv[1]) == "--version") return 0;
  if (argc != 3) {
    std::cerr << "Usage: contest_driver INPUT TIMEOUT_SECONDS\n";
    return 2;
  }
  const auto started = std::chrono::steady_clock::now();
  char* end = nullptr;
  const long budget = std::strtol(argv[2], &end, 10);
  if (*end != '\0' || budget <= 0 || budget > 600) return 2;
  const auto problem = ReadContestJson(argv[1]);
  std::cout << "INPUT_LOADED " << SecondsSince(started) << std::endl;
  xla::spmd::AutoShardingSolverParams parameters;
  parameters.solver_timeout = absl::Seconds(budget);
  parameters.enable_output = true;
  const auto result = xla::spmd::FormulateAndSolveMIPFromProblem(problem, parameters);
  if (!result.ok()) {
    std::cout << "RESULT " << Json{{"status", "NO_SOLUTION_RETURNED"},
                                    {"details", result.status().ToString()},
                                    {"seconds", SecondsSince(started)}}.dump()
              << std::endl;
    return 0;
  }
  const iopddl::Solution strategy(result->s_val.begin(), result->s_val.end());
  std::cout << "RESULT " << Json{{"status", result->is_optimal ? "OPTIMAL" : "FEASIBLE"},
                                  {"seconds", SecondsSince(started)},
                                  {"strategy", strategy}}.dump()
            << std::endl;
  return 0;
}

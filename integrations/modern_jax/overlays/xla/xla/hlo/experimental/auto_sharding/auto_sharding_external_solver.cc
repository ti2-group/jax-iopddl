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

#include "xla/hlo/experimental/auto_sharding/auto_sharding_external_solver.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_solver.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_iopddl.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_strategy.h"
#include "xla/hlo/experimental/auto_sharding/iopddl.h"
#include "tsl/platform/env.h"
#include "tsl/platform/path.h"
#include "xla/tsl/platform/subprocess.h"

namespace xla {
namespace spmd {
namespace {

constexpr int64_t kDefaultTimeoutSeconds = 60;

struct PreparedProblem {
  iopddl::Problem problem;
  // reduced_to_original[node][reduced_strategy] = original_strategy.
  std::vector<std::vector<NodeStrategyIdx>> reduced_to_original;
};

std::optional<std::string> GetEnv(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return std::nullopt;
  return std::string(value);
}

bool EnvEnabled(const char* name) {
  auto value = GetEnv(name);
  return value && (*value == "1" || *value == "true" || *value == "yes");
}

bool IsDominated(const iopddl::Problem& problem, NodeIdx node,
                 NodeStrategyIdx candidate, NodeStrategyIdx alternative) {
  const auto& candidate_strategy = problem.nodes[node].strategies[candidate];
  const auto& alternative_strategy =
      problem.nodes[node].strategies[alternative];
  if (alternative_strategy.cost > candidate_strategy.cost ||
      alternative_strategy.usage > candidate_strategy.usage) {
    return false;
  }
  bool strictly_better =
      alternative_strategy.cost < candidate_strategy.cost ||
      alternative_strategy.usage < candidate_strategy.usage;
  for (const auto& edge : problem.edges) {
    if (edge.nodes[0] != node && edge.nodes[1] != node) continue;
    const NodeIdx left = edge.nodes[0];
    const NodeIdx right = edge.nodes[1];
    const int64_t right_size = problem.nodes[right].strategies.size();
    if (left == node) {
      for (NodeStrategyIdx other = 0;
           other < problem.nodes[right].strategies.size(); ++other) {
        const auto candidate_cost =
            edge.strategies[candidate * right_size + other].cost;
        const auto alternative_cost =
            edge.strategies[alternative * right_size + other].cost;
        if (alternative_cost > candidate_cost) return false;
        strictly_better |= alternative_cost < candidate_cost;
      }
    } else {
      for (NodeStrategyIdx other = 0;
           other < problem.nodes[left].strategies.size(); ++other) {
        const auto candidate_cost =
            edge.strategies[other * right_size + candidate].cost;
        const auto alternative_cost =
            edge.strategies[other * right_size + alternative].cost;
        if (alternative_cost > candidate_cost) return false;
        strictly_better |= alternative_cost < candidate_cost;
      }
    }
  }
  // Deterministically retain one representative of otherwise identical
  // strategies instead of allowing equivalent pairs to remove each other.
  return strictly_better || alternative < candidate;
}

PreparedProblem PrepareProblem(const iopddl::Problem& original,
                               bool prune_dominated) {
  PreparedProblem prepared;
  prepared.problem.name = original.name;
  prepared.problem.usage_limit = original.usage_limit;
  prepared.reduced_to_original.resize(original.nodes.size());
  for (NodeIdx node = 0; node < original.nodes.size(); ++node) {
    std::vector<bool> keep(original.nodes[node].strategies.size(), true);
    if (prune_dominated) {
      for (NodeStrategyIdx candidate = 0; candidate < keep.size(); ++candidate) {
        for (NodeStrategyIdx alternative = 0; alternative < keep.size();
             ++alternative) {
          if (candidate != alternative &&
              IsDominated(original, node, candidate, alternative)) {
            keep[candidate] = false;
            break;
          }
        }
      }
    }
    iopddl::Node reduced_node;
    reduced_node.interval = original.nodes[node].interval;
    for (NodeStrategyIdx strategy = 0; strategy < keep.size(); ++strategy) {
      if (!keep[strategy]) continue;
      reduced_node.strategies.push_back(
          original.nodes[node].strategies[strategy]);
      prepared.reduced_to_original[node].push_back(strategy);
    }
    prepared.problem.nodes.push_back(std::move(reduced_node));
  }
  for (const auto& original_edge : original.edges) {
    const NodeIdx left = original_edge.nodes[0];
    const NodeIdx right = original_edge.nodes[1];
    const int64_t original_right_size =
        original.nodes[right].strategies.size();
    iopddl::Edge reduced_edge;
    reduced_edge.nodes = original_edge.nodes;
    for (NodeStrategyIdx left_strategy :
         prepared.reduced_to_original[left]) {
      for (NodeStrategyIdx right_strategy :
           prepared.reduced_to_original[right]) {
        reduced_edge.strategies.push_back(original_edge.strategies[
            left_strategy * original_right_size + right_strategy]);
      }
    }
    prepared.problem.edges.push_back(std::move(reduced_edge));
  }
  return prepared;
}

void AppendIntArray(const std::vector<iopddl::Strategy>& strategies,
                    bool usage, std::string* output) {
  absl::StrAppend(output, "[");
  for (int64_t i = 0; i < strategies.size(); ++i) {
    if (i != 0) absl::StrAppend(output, ",");
    absl::StrAppend(output,
                    usage ? strategies[i].usage : strategies[i].cost);
  }
  absl::StrAppend(output, "]");
}

void AppendJsonString(absl::string_view value, std::string* output) {
  absl::StrAppend(output, "\"", absl::CEscape(value), "\"");
}

void AppendReferencePlan(const AutoShardingSolverRequest& request,
                         const iopddl::Problem& problem,
                         std::string* output) {
  absl::StrAppend(output,
                  "\"reference_plan\":{\"source\":"
                  "\"xla-sharding-propagation\",\"instruction_names\":[");
  for (int64_t node = 0; node < request.instruction_names_size(); ++node) {
    if (node != 0) absl::StrAppend(output, ",");
    AppendJsonString(request.instruction_names(node), output);
  }
  absl::StrAppend(output, "],\"opcodes\":[");
  for (int64_t node = 0; node < request.opcodes_size(); ++node) {
    if (node != 0) absl::StrAppend(output, ",");
    AppendJsonString(request.opcodes(node), output);
  }
  absl::StrAppend(output, "],\"follow\":[");
  for (int64_t node = 0; node < request.s_follow_size(); ++node) {
    if (node != 0) absl::StrAppend(output, ",");
    absl::StrAppend(output, request.s_follow(node));
  }
  absl::StrAppend(output, "],\"strategy_names\":[");
  for (int64_t node = 0; node < request.strategy_names_size(); ++node) {
    if (node != 0) absl::StrAppend(output, ",");
    absl::StrAppend(output, "[");
    const auto& names = request.strategy_names(node).names();
    for (int64_t strategy = 0; strategy < names.size(); ++strategy) {
      if (strategy != 0) absl::StrAppend(output, ",");
      AppendJsonString(names.Get(strategy), output);
    }
    absl::StrAppend(output, "]");
  }
  absl::StrAppend(output, "],\"strategy_compute_costs\":[");
  for (int64_t node = 0; node < request.computation_costs_size(); ++node) {
    if (node != 0) absl::StrAppend(output, ",");
    absl::StrAppend(output, "[");
    const auto& costs = request.computation_costs(node).costs();
    for (int64_t strategy = 0; strategy < costs.size(); ++strategy) {
      if (strategy != 0) absl::StrAppend(output, ",");
      absl::StrAppend(output, costs.Get(strategy));
    }
    absl::StrAppend(output, "]");
  }
  absl::StrAppend(output, "],\"strategy_communication_costs\":[");
  for (int64_t node = 0; node < request.communication_costs_size(); ++node) {
    if (node != 0) absl::StrAppend(output, ",");
    absl::StrAppend(output, "[");
    const auto& costs = request.communication_costs(node).costs();
    for (int64_t strategy = 0; strategy < costs.size(); ++strategy) {
      if (strategy != 0) absl::StrAppend(output, ",");
      absl::StrAppend(output, costs.Get(strategy));
    }
    absl::StrAppend(output, "]");
  }
  absl::StrAppend(output, "],\"departure_costs\":[");
  for (int64_t node = 0; node < request.departure_costs_size(); ++node) {
    if (node != 0) absl::StrAppend(output, ",");
    absl::StrAppend(output, "[");
    const auto& costs = request.departure_costs(node).costs();
    for (int64_t strategy = 0; strategy < costs.size(); ++strategy) {
      if (strategy != 0) absl::StrAppend(output, ",");
      absl::StrAppend(output, costs.Get(strategy));
    }
    absl::StrAppend(output, "]");
  }
  absl::StrAppend(output, "]");
  bool complete_incumbent = request.departure_costs_size() > 0;
  for (const auto& costs : request.departure_costs()) {
    complete_incumbent &=
        std::find(costs.costs().begin(), costs.costs().end(), 0.0) !=
        costs.costs().end();
  }
  std::vector<int64_t> incumbents(request.departure_costs_size(), -1);
  if (complete_incumbent) {
    // Cost-graph simplification does not guarantee that a followee precedes
    // all of its followers. Resolve every equivalence class to its root before
    // choosing a warm-start strategy instead of relying on node order.
    std::vector<int64_t> follow_roots(request.s_follow_size(), -1);
    for (int64_t node = 0; node < request.s_follow_size(); ++node) {
      int64_t current = node;
      for (int64_t step = 0; step <= request.s_follow_size(); ++step) {
        const int64_t followee = request.s_follow(current);
        if (followee < 0) {
          follow_roots[node] = current;
          break;
        }
        if (followee >= request.s_follow_size()) break;
        current = followee;
      }
      complete_incumbent &= follow_roots[node] >= 0;
    }
    for (int64_t node = 0; node < request.departure_costs_size(); ++node) {
      if (request.s_follow(node) >= 0) continue;
      const auto& costs = request.departure_costs(node).costs();
      int64_t incumbent = -1;
      for (int64_t strategy = 0; strategy < costs.size(); ++strategy) {
        if (costs.Get(strategy) != 0) continue;
        bool matches_followers = true;
        for (int64_t follower = 0; follower < request.s_follow_size();
             ++follower) {
          if (follow_roots[follower] != node) continue;
          if (strategy >= request.departure_costs(follower).costs_size() ||
              request.departure_costs(follower).costs(strategy) != 0.0) {
            matches_followers = false;
            break;
          }
        }
        if (!matches_followers) continue;
        if (incumbent < 0 ||
            problem.nodes[node].strategies[strategy].usage <
                problem.nodes[node].strategies[incumbent].usage ||
            (problem.nodes[node].strategies[strategy].usage ==
                 problem.nodes[node].strategies[incumbent].usage &&
             problem.nodes[node].strategies[strategy].cost <
                 problem.nodes[node].strategies[incumbent].cost)) {
          incumbent = strategy;
        }
      }
      complete_incumbent &= incumbent >= 0;
      incumbents[node] = incumbent;
    }
    // A follower's solver variable is the followee's strategy index.  Several
    // physical shardings can be propagation-equivalent, so choosing each
    // node's first zero-departure entry independently can create an impossible
    // warm start even though every individual node matches propagation.
    for (int64_t node = 0; node < request.s_follow_size(); ++node) {
      const int64_t root = follow_roots[node];
      if (root < 0 || incumbents[root] < 0) {
        complete_incumbent = false;
        continue;
      }
      CHECK_LT(incumbents[root], request.departure_costs(node).costs_size());
      incumbents[node] = incumbents[root];
    }
  }
  if (complete_incumbent) {
    absl::StrAppend(output, ",\"initial_solution\":[");
    for (int64_t node = 0; node < incumbents.size(); ++node) {
      if (node != 0) absl::StrAppend(output, ",");
      absl::StrAppend(output, incumbents[node]);
    }
    absl::StrAppend(output, "]");
  }
  absl::StrAppend(output, ",\"strategy_input_shardings\":[");
  for (int64_t node = 0;
       node < request.strategy_input_sharding_names_size(); ++node) {
    if (node != 0) absl::StrAppend(output, ",");
    absl::StrAppend(output, "[");
    const auto& names = request.strategy_input_sharding_names(node).names();
    for (int64_t strategy = 0; strategy < names.size(); ++strategy) {
      if (strategy != 0) absl::StrAppend(output, ",");
      AppendJsonString(names.Get(strategy), output);
    }
    absl::StrAppend(output, "]");
  }
  absl::StrAppend(output, "]},");
}

std::string SerializeProblem(const iopddl::Problem& problem,
                             const AutoShardingSolverRequest* request) {
  const std::string cost_model =
      GetEnv("XLA_AUTO_SHARDING_COST_MODEL").value_or("legacy");
  std::string json =
      "{\"schema\":\"xla-iopddl-auto-sharding-problem\","
      "\"schema_version\":2,\"cost_model\":{\"mode\":\"";
  absl::StrAppend(&json, cost_model == "calibrated" ? "calibrated" : "legacy",
                  "\",\"objective_unit\":\"",
                  cost_model == "calibrated" ? "nanoseconds" : "legacy_units",
                  "\",\"components\":{\"topology_collectives\":",
                  cost_model == "calibrated" ? "true" : "false",
                  ",\"partitioned_roofline\":",
                  cost_model == "calibrated" ? "true" : "false",
                  ",\"legacy_replication_heuristic\":",
                  cost_model == "calibrated" ? "false" : "true",
                  ",\"exact_local_dot_work\":",
                  GetEnv("XLA_AUTO_SHARDING_LOCAL_DOT_WORK_MODEL")
                              .value_or("exact_dimensions") ==
                          "exact_dimensions"
                      ? "true"
                      : "false",
                  ",\"materialization_memory\":",
                  cost_model == "calibrated" ? "true" : "false", "}},");
  if (request != nullptr) AppendReferencePlan(*request, problem, &json);
  absl::StrAppend(&json,
      "\"problem\":{\"name\":\"xla-auto-sharding\",\"nodes\":{"
      "\"intervals\":[");
  for (int64_t i = 0; i < problem.nodes.size(); ++i) {
    if (i != 0) absl::StrAppend(&json, ",");
    absl::StrAppend(&json, "[", problem.nodes[i].interval.first, ",",
                    problem.nodes[i].interval.second, "]");
  }
  absl::StrAppend(&json, "],\"costs\":[");
  for (int64_t i = 0; i < problem.nodes.size(); ++i) {
    if (i != 0) absl::StrAppend(&json, ",");
    AppendIntArray(problem.nodes[i].strategies, /*usage=*/false, &json);
  }
  absl::StrAppend(&json, "],\"usages\":[");
  for (int64_t i = 0; i < problem.nodes.size(); ++i) {
    if (i != 0) absl::StrAppend(&json, ",");
    AppendIntArray(problem.nodes[i].strategies, /*usage=*/true, &json);
  }
  absl::StrAppend(&json, "]},\"edges\":{\"nodes\":[");
  for (int64_t i = 0; i < problem.edges.size(); ++i) {
    if (i != 0) absl::StrAppend(&json, ",");
    absl::StrAppend(&json, "[", problem.edges[i].nodes[0], ",",
                    problem.edges[i].nodes[1], "]");
  }
  absl::StrAppend(&json, "],\"costs\":[");
  for (int64_t i = 0; i < problem.edges.size(); ++i) {
    if (i != 0) absl::StrAppend(&json, ",");
    AppendIntArray(problem.edges[i].strategies, /*usage=*/false, &json);
  }
  const int64_t usage_limit = problem.usage_limit.value_or(
      std::numeric_limits<int64_t>::max() / 4);
  absl::StrAppend(&json, "]},\"usage_limit\":", usage_limit, "}}\n");
  return json;
}

absl::Status WriteOrtoolsArtifacts(
    const AutoShardingSolverRequest& request, const iopddl::Problem& problem,
    const AutoShardingSolverOutput& solution,
    const AutoShardingSolverParams& params, absl::Duration elapsed,
    std::optional<int64_t> max_usage_override = std::nullopt) {
  const auto dump_dir = GetEnv("XLA_IOPDDL_DUMP_DIR");
  if (!dump_dir) return absl::OkStatus();

  tsl::Env* env = tsl::Env::Default();
  const absl::Status create_status = env->RecursivelyCreateDir(*dump_dir);
  if (!create_status.ok()) return create_status;
  const absl::Status problem_status = tsl::WriteStringToFile(
      env, tsl::io::JoinPath(*dump_dir, "problem.json"),
      SerializeProblem(problem, &request));
  if (!problem_status.ok()) return problem_status;

  auto exact_cost = iopddl::Evaluate(problem, solution.s_val);
  if (!exact_cost.ok()) return exact_cost.status();
  const AutoShardingEvaluation evaluation = Evaluate(problem, solution, params);
  const int64_t legacy_max_usage =
      evaluation.total.max_usage > std::numeric_limits<int64_t>::max()
          ? std::numeric_limits<int64_t>::max()
          : static_cast<int64_t>(evaluation.total.max_usage);
  const std::string backend = "cpsat";
  std::string json;
  absl::StrAppend(
      &json, "{\n  \"schema_version\": 1,\n  \"status\": \"feasible\",\n",
      "  \"backend\": \"ortools-", backend,
      "\",\n  \"objective\": \"", *exact_cost,
      "\",\n  \"proven_optimal\": ", solution.is_optimal ? "true" : "false",
      ",\n  \"num_workers\": ", params.num_workers,
      ",\n  \"deterministic_mode\": ", params.deterministic_mode ? "true" : "false",
      ",\n  \"timeout_seconds\": ", request.solver_timeout().solver_timeout_in_seconds(),
      ",\n  \"elapsed_seconds\": ", absl::ToDoubleSeconds(elapsed),
      ",\n  \"max_usage\": ",
      max_usage_override.value_or(legacy_max_usage),
      ",\n  \"strategies\": [");
  for (int64_t i = 0; i < solution.s_val.size(); ++i) {
    if (i != 0) absl::StrAppend(&json, ", ");
    absl::StrAppend(&json, solution.s_val[i]);
  }
  absl::StrAppend(&json, "]\n}\n");
  return tsl::WriteStringToFile(
      env, tsl::io::JoinPath(*dump_dir, "solution.json"), json);
}

absl::StatusOr<std::vector<NodeStrategyIdx>> ParseStrategies(
    const std::string& json, int64_t expected_size) {
  constexpr char kKey[] = "\"strategies\":";
  size_t cursor = json.find(kKey);
  if (cursor == std::string::npos) {
    return absl::DataLossError("IOPDDL result has no strategies field");
  }
  cursor = json.find('[', cursor + sizeof(kKey) - 1);
  if (cursor == std::string::npos) {
    return absl::DataLossError("IOPDDL strategies field is not an array");
  }
  ++cursor;
  std::vector<NodeStrategyIdx> result;
  while (cursor < json.size()) {
    while (cursor < json.size() &&
           (std::isspace(static_cast<unsigned char>(json[cursor])) ||
            json[cursor] == ',')) {
      ++cursor;
    }
    if (cursor >= json.size()) break;
    if (json[cursor] == ']') break;
    size_t end = cursor;
    if (json[end] == '-') ++end;
    while (end < json.size() &&
           std::isdigit(static_cast<unsigned char>(json[end]))) {
      ++end;
    }
    int64_t strategy = -1;
    if (end == cursor || !absl::SimpleAtoi(json.substr(cursor, end - cursor),
                                           &strategy)) {
      return absl::DataLossError("Invalid strategy index in IOPDDL result");
    }
    result.push_back(strategy);
    cursor = end;
  }
  if (result.size() != expected_size) {
    return absl::DataLossError(absl::StrCat(
        "IOPDDL returned ", result.size(), " strategies for ", expected_size,
        " nodes"));
  }
  return result;
}

absl::Status ValidateResultEnvelope(const std::string& json) {
  constexpr char kSchema[] = "\"schema_version\":";
  size_t cursor = json.find(kSchema);
  if (cursor == std::string::npos) {
    return absl::DataLossError("IOPDDL result has no schema_version field");
  }
  cursor += sizeof(kSchema) - 1;
  while (cursor < json.size() &&
         std::isspace(static_cast<unsigned char>(json[cursor]))) {
    ++cursor;
  }
  size_t end = cursor;
  while (end < json.size() &&
         std::isdigit(static_cast<unsigned char>(json[end]))) {
    ++end;
  }
  int64_t schema_version = 0;
  if (end == cursor ||
      !absl::SimpleAtoi(json.substr(cursor, end - cursor), &schema_version) ||
      (schema_version != 1 && schema_version != 2)) {
    return absl::DataLossError("Unsupported IOPDDL result schema_version");
  }

  constexpr char kStatus[] = "\"status\":";
  cursor = json.find(kStatus);
  if (cursor == std::string::npos) {
    return absl::DataLossError("IOPDDL result has no status field");
  }
  cursor = json.find('"', cursor + sizeof(kStatus) - 1);
  if (cursor == std::string::npos) {
    return absl::DataLossError("IOPDDL result status is not a string");
  }
  const size_t status_end = json.find('"', cursor + 1);
  if (status_end == std::string::npos) {
    return absl::DataLossError("IOPDDL result status is unterminated");
  }
  const std::string status = json.substr(cursor + 1, status_end - cursor - 1);
  if (status != "feasible") {
    return absl::ResourceExhaustedError(
        absl::StrCat("IOPDDL returned status '", status, "'"));
  }
  return absl::OkStatus();
}

bool ParseBool(const std::string& json, const char* key, bool default_value) {
  size_t cursor = json.find(key);
  if (cursor == std::string::npos) return default_value;
  cursor = json.find(':', cursor);
  if (cursor == std::string::npos) return default_value;
  ++cursor;
  while (cursor < json.size() &&
         std::isspace(static_cast<unsigned char>(json[cursor]))) {
    ++cursor;
  }
  return json.compare(cursor, 4, "true") == 0;
}

absl::Status ValidateSolution(const iopddl::Problem& problem,
                              const std::vector<NodeStrategyIdx>& solution) {
  for (int64_t node = 0; node < solution.size(); ++node) {
    if (solution[node] < 0 ||
        solution[node] >= problem.nodes[node].strategies.size()) {
      return absl::DataLossError(
          absl::StrCat("IOPDDL returned invalid strategy ", solution[node],
                       " for node ", node));
    }
    if (problem.nodes[node].strategies[solution[node]].cost >= kInfinityInt) {
      return absl::ResourceExhaustedError(
          absl::StrCat("IOPDDL selected a forbidden strategy for node ", node));
    }
  }
  for (const auto& edge : problem.edges) {
    const int64_t right_size =
        problem.nodes[edge.nodes[1]].strategies.size();
    const int64_t edge_strategy =
        solution[edge.nodes[0]] * right_size + solution[edge.nodes[1]];
    if (edge.strategies[edge_strategy].cost >= kInfinityInt) {
      return absl::ResourceExhaustedError(
          "IOPDDL selected a forbidden edge strategy");
    }
  }
  auto evaluated = iopddl::Evaluate(problem, solution);
  if (!evaluated.ok()) return evaluated.status();
  return absl::OkStatus();
}

int64_t TimeoutSeconds(const AutoShardingSolverParams& params) {
  if (auto override = GetEnv("XLA_IOPDDL_TIMEOUT_SECONDS")) {
    int64_t parsed = 0;
    if (absl::SimpleAtoi(*override, &parsed) && parsed > 0) return parsed;
  }
  if (params.solver_timeout != absl::InfiniteDuration()) {
    return std::max<int64_t>(1, absl::ToInt64Seconds(params.solver_timeout));
  }
  return kDefaultTimeoutSeconds;
}

int64_t PositiveIntegerEnvironment(const char* name, int64_t fallback) {
  if (auto override = GetEnv(name)) {
    int64_t parsed = 0;
    if (absl::SimpleAtoi(*override, &parsed) && parsed > 0) return parsed;
    LOG(WARNING) << "Ignoring invalid " << name << "=" << *override;
  }
  return fallback;
}

int64_t RequestPeakUsage(const AutoShardingSolverRequest& request,
                         const std::vector<NodeStrategyIdx>& strategies) {
  int64_t max_time = -1;
  for (const auto& interval : request.node_intervals()) {
    if (interval.first() <= interval.second()) {
      max_time = std::max(max_time, interval.second());
    }
  }
  if (max_time < 0) return 0;
  std::vector<absl::int128> usage(max_time + 1, 0);
  for (NodeIdx node = 0; node < request.num_nodes(); ++node) {
    const auto& interval = request.node_intervals(node);
    if (interval.first() > interval.second()) continue;
    const int64_t bytes =
        request.memory_costs(node).costs(strategies[node]);
    for (int64_t time = interval.first(); time <= interval.second(); ++time) {
      usage[time] += bytes;
    }
  }
  absl::int128 peak = 0;
  for (const absl::int128 bytes : usage) peak = std::max(peak, bytes);
  return peak > std::numeric_limits<int64_t>::max()
             ? std::numeric_limits<int64_t>::max()
             : static_cast<int64_t>(peak);
}

// Source node numbers differ across occurrences. All other layout information
// (including operand order and device assignment) must agree.
std::string InputLayout(std::string name) {
  size_t pos = 0;
  while ((pos = name.find("src=", pos)) != std::string::npos) {
    pos += 4;
    const size_t end = name.find_first_not_of("0123456789", pos);
    if (end != std::string::npos && name[end] == ':') name.erase(pos, end - pos);
  }
  return name;
}

// Match ConvertToProblem's integer coefficients, including its constant edge
// shifts. Preserve the request's original follower, alias and interval encoding.
AutoShardingSolverRequest IntegerPricedRequest(
    const AutoShardingSolverRequest& request, const iopddl::Problem& problem) {
  AutoShardingSolverRequest result = request;
  for (NodeIdx i = 0; i < request.num_nodes(); ++i) {
    for (int j = 0; j < request.s_len(i); ++j) {
      const auto& strategy = problem.nodes[i].strategies[j];
      result.mutable_computation_costs(i)->set_costs(
          j, strategy.cost == kInfinityInt ? kInfinityCost : strategy.cost);
      result.mutable_communication_costs(i)->set_costs(j, 0);
      result.mutable_memory_costs(i)->set_costs(j, strategy.usage);
    }
  }
  for (int i = 0; i < request.edges_size(); ++i) {
    auto* costs = result.mutable_resharding_costs(i);
    for (int j = 0; j < costs->costs_size(); ++j) {
      const auto cost = problem.edges[i].strategies[j].cost;
      costs->set_costs(j, cost == kInfinityInt ? kInfinityCost : cost);
    }
  }
  return result;
}

}  // namespace

absl::Status ApplyCrosscuts(const char* path, AutoShardingSolverRequest& request,
                           bool check_original) {
  std::ifstream input(path);
  std::string original;
  if (check_original &&
      (!std::getline(input, original) ||
       original + "\n" != SerializeProblem(ConvertToProblem(request), &request))) {
    return absl::InvalidArgumentError("Crosscuts require the matching untied export");
  }
  int count;
  if (!(input >> count) || count <= 0 || count >= request.num_nodes()) {
    return absl::InvalidArgumentError("Invalid crosscut count");
  }
  std::vector<bool> anchor(request.num_nodes(), false);
  for (int row = 0; row < count; ++row) {
    int a, b;
    if (!(input >> a >> b) || a < 0 || b < 0 || a >= request.num_nodes() ||
        b >= request.num_nodes() || a == b || anchor[b] ||
        request.s_follow(a) >= 0 || request.s_follow(b) >= 0 ||
        request.s_len(a) <= 1 || request.s_len(a) != request.s_len(b) ||
        request.opcodes(a) != request.opcodes(b)) {
      return absl::InvalidArgumentError(absl::StrCat("Invalid crosscut row ", row));
    }
    for (int j = 0; j < request.s_len(a); ++j) {
      if (request.strategy_names(a).names(j) != request.strategy_names(b).names(j) ||
          InputLayout(request.strategy_input_sharding_names(a).names(j)) !=
              InputLayout(request.strategy_input_sharding_names(b).names(j))) {
        return absl::InvalidArgumentError("Different crosscut strategy domains");
      }
    }
    anchor[a] = true;
    request.set_s_follow(b, a);
  }
  std::string extra;
  if (input >> extra) {
    return absl::InvalidArgumentError("Unexpected trailing crosscut data");
  }
  // Existing followers already point directly to leaders. A star adds at
  // most one hop. CP-SAT shares the root vector, JSON emits binary equalities.
  for (NodeIdx i = 0; i < request.num_nodes(); ++i) {
    const NodeIdx parent = request.s_follow(i);
    if (parent >= 0 && request.s_follow(parent) >= 0) {
      request.set_s_follow(i, request.s_follow(parent));
    }
  }
  LOG(INFO) << "Applied " << count << " crosscut equalities";
  return absl::OkStatus();
}

absl::StatusOr<AutoShardingSolverOutput> SolveWithOrtoolsArtifacts(
    const AutoShardingSolverRequest& request,
    const iopddl::Problem& problem, const AutoShardingSolverParams& params) {
  AutoShardingSolverParams seeded_params = params;
  if (const auto workers = GetEnv("XLA_AUTO_SHARDING_CPSAT_WORKERS")) {
    if (!absl::SimpleAtoi(*workers, &seeded_params.num_workers) ||
        seeded_params.num_workers <= 0) {
      return absl::InvalidArgumentError("Invalid XLA_AUTO_SHARDING_CPSAT_WORKERS");
    }
  }
  // Match a wall-clock benchmark without changing the OpenXLA default.
  if (EnvEnabled("XLA_AUTO_SHARDING_CPSAT_WALL_TIME")) {
    seeded_params.deterministic_mode = false;
  }
  if (const auto warm_start = GetEnv(
          "XLA_AUTO_SHARDING_ORTOOLS_WARM_START_SOLUTION")) {
    std::string solution_json;
    const absl::Status read_status =
        tsl::ReadFileToString(tsl::Env::Default(), *warm_start, &solution_json);
    if (!read_status.ok()) return read_status;
    const absl::Status envelope_status = ValidateResultEnvelope(solution_json);
    if (!envelope_status.ok()) return envelope_status;
    auto strategies = ParseStrategies(solution_json, problem.nodes.size());
    if (!strategies.ok()) return strategies.status();
    const absl::Status validation = ValidateSolution(problem, *strategies);
    if (!validation.ok()) return validation;
    seeded_params.s_hint = std::move(*strategies);
    LOG(INFO) << "Using validated OR-Tools warm start from " << *warm_start;
  }
  const absl::Time start = absl::Now();
  const auto priced_request = IntegerPricedRequest(request, problem);
  if (const auto path = GetEnv("XLA_IOPDDL_REQUEST_OUT")) {
    auto* env = tsl::Env::Default();
    const absl::Status request_status =
        tsl::WriteStringToFile(env, *path, priced_request.SerializeAsString());
    if (!request_status.ok()) return request_status;
    const absl::Status graph_status = tsl::WriteStringToFile(
        env, *path + ".json", SerializeProblem(problem, &request));
    if (!graph_status.ok()) return graph_status;
    return absl::CancelledError("IOPDDL native request exported");
  }

  auto solution = FormulateAndSolveMIPFromSolverRequest(priced_request, seeded_params);
  const absl::Duration elapsed = absl::Now() - start;
  if (!solution.ok()) return solution.status();
  const absl::Status validation = ValidateSolution(problem, solution->s_val);
  if (!validation.ok()) return validation;
  const int64_t max_usage = RequestPeakUsage(priced_request, solution->s_val);
  if (request.memory_budget() > 0 && max_usage > request.memory_budget()) {
    return absl::InternalError(absl::StrCat(
        "OR-Tools returned an over-budget plan: ", max_usage, " > ",
        request.memory_budget()));
  }
  const absl::Status artifact_status =
      WriteOrtoolsArtifacts(request, problem, *solution, seeded_params, elapsed,
                            max_usage);
  if (!artifact_status.ok()) return artifact_status;
  auto exact_cost = iopddl::Evaluate(problem, solution->s_val);
  if (!exact_cost.ok()) return exact_cost.status();
  LOG(INFO) << "OR-Tools exact objective: " << *exact_cost;
  LOG(INFO) << "OR-Tools modeled peak live node usage: "
            << max_usage;
  return solution;
}

absl::StatusOr<AutoShardingSolverOutput> SolveWithExternalIopddl(
    const AutoShardingSolverRequest& request,
    const iopddl::Problem& problem, const AutoShardingSolverParams& params) {
  if (const auto replay_path =
          GetEnv("XLA_IOPDDL_REPLAY_ORIGINAL_SOLUTION")) {
    std::string replay_json;
    const absl::Status read_status = tsl::ReadFileToString(
        tsl::Env::Default(), *replay_path, &replay_json);
    if (!read_status.ok()) return read_status;
    auto replay = ParseStrategies(replay_json, problem.nodes.size());
    if (!replay.ok()) return replay.status();
    const absl::Status validation = ValidateSolution(problem, *replay);
    if (!validation.ok()) return validation;
    const int64_t max_usage = RequestPeakUsage(request, *replay);
    if (request.memory_budget() > 0 && max_usage > request.memory_budget()) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Replayed IOPDDL plan is over budget: ", max_usage, " > ",
          request.memory_budget()));
    }
    auto total_cost = iopddl::Evaluate(problem, *replay);
    if (!total_cost.ok()) return total_cost.status();
    LOG(INFO) << "Replaying validated original IOPDDL strategy vector from "
              << *replay_path << " with objective " << *total_cost
              << " and modeled peak usage " << max_usage;
    return AutoShardingSolverOutput{
        .s_val = std::move(*replay),
        .cost = static_cast<double>(*total_cost),
        .is_optimal = false};
  }
  auto solver_path = GetEnv("XLA_IOPDDL_SOLVER_PATH");
  if (!solver_path) {
    return absl::FailedPreconditionError(
        "XLA_IOPDDL_SOLVER_PATH must name the IOPDDL executable");
  }
  tsl::Env* env = tsl::Env::Default();
  if (!env->FileExists(*solver_path).ok()) {
    return absl::NotFoundError(
        absl::StrCat("IOPDDL executable not found: ", *solver_path));
  }

  std::string problem_path;
  std::string solution_path;
  const auto dump_dir = GetEnv("XLA_IOPDDL_DUMP_DIR");
  if (dump_dir) {
    const absl::Status create_status = env->RecursivelyCreateDir(*dump_dir);
    if (!create_status.ok()) return create_status;
    problem_path = tsl::io::JoinPath(*dump_dir, "problem.json");
    solution_path = tsl::io::JoinPath(*dump_dir, "solution.json");
  } else {
    if (!env->LocalTempFilename(&problem_path) ||
        !env->LocalTempFilename(&solution_path)) {
      return absl::InternalError("Failed to allocate IOPDDL temporary files");
    }
  }

  PreparedProblem prepared =
      PrepareProblem(problem, EnvEnabled("XLA_IOPDDL_PRUNE_DOMINATED"));
  int64_t original_strategies = 0;
  int64_t reduced_strategies = 0;
  for (const auto& node : problem.nodes) {
    original_strategies += node.strategies.size();
  }
  for (const auto& node : prepared.problem.nodes) {
    reduced_strategies += node.strategies.size();
  }
  LOG(INFO) << "IOPDDL strategies: " << original_strategies << " -> "
            << reduced_strategies;
  const bool strategies_are_identity = original_strategies == reduced_strategies;
  const absl::Status write_status = tsl::WriteStringToFile(
      env, problem_path,
      SerializeProblem(prepared.problem,
                       strategies_are_identity ? &request : nullptr));
  if (!write_status.ok()) return write_status;

  const int64_t timeout_seconds = TimeoutSeconds(params);
  const int64_t seed = PositiveIntegerEnvironment("XLA_IOPDDL_SEED", 1);
  const int64_t forks = PositiveIntegerEnvironment("XLA_IOPDDL_NUM_FORKS", 8);
  tsl::SubProcess process;
  std::vector<std::string> solver_args = {
      *solver_path, problem_path, std::to_string(timeout_seconds), "-s",
      std::to_string(seed), "-j", std::to_string(forks)};
  if (const auto method = GetEnv("XLA_IOPDDL_METHOD");
      method && !method->empty()) {
    solver_args.insert(solver_args.end(), {"--method", *method});
  }
  solver_args.insert(solver_args.end(),
                     {"-q", "--solution-out", solution_path});
  process.SetProgram(*solver_path, solver_args);
  process.SetChannelAction(tsl::CHAN_STDOUT, tsl::ACTION_PIPE);
  process.SetChannelAction(tsl::CHAN_STDERR, tsl::ACTION_PIPE);
  if (!process.Start()) {
    return absl::InternalError("Failed to start the external IOPDDL solver");
  }
  std::string stdout_output;
  std::string stderr_output;
  const int exit_code = process.Communicate(
      /*stdin_input=*/nullptr, &stdout_output, &stderr_output);

  std::string solution_json;
  const absl::Status read_status =
      tsl::ReadFileToString(env, solution_path, &solution_json);
  if (!read_status.ok()) {
    return absl::InternalError(absl::StrCat(
        "IOPDDL produced no solution (exit ", exit_code, "): ",
        stderr_output));
  }
  const absl::Status envelope_status = ValidateResultEnvelope(solution_json);
  if (!envelope_status.ok()) return envelope_status;
  auto reduced_solution =
      ParseStrategies(solution_json, prepared.problem.nodes.size());
  if (!reduced_solution.ok()) return reduced_solution.status();
  std::vector<NodeStrategyIdx> strategies(reduced_solution->size());
  for (NodeIdx node = 0; node < reduced_solution->size(); ++node) {
    const NodeStrategyIdx reduced_strategy = reduced_solution->at(node);
    if (reduced_strategy < 0 ||
        reduced_strategy >= prepared.reduced_to_original[node].size()) {
      return absl::DataLossError("IOPDDL returned an invalid reduced strategy");
    }
    strategies[node] =
        prepared.reduced_to_original[node][reduced_strategy];
  }
  const absl::Status validation = ValidateSolution(problem, strategies);
  if (!validation.ok()) return validation;
  auto total_cost = iopddl::Evaluate(problem, strategies);
  if (!total_cost.ok()) return total_cost.status();

  if (!dump_dir) {
    const absl::Status problem_delete = env->DeleteFile(problem_path);
    const absl::Status solution_delete = env->DeleteFile(solution_path);
    if (!problem_delete.ok() || !solution_delete.ok()) {
      LOG(WARNING) << "Failed to remove an IOPDDL temporary file";
    }
  }
  LOG(INFO) << "External IOPDDL objective: " << *total_cost;
  return AutoShardingSolverOutput{
      .s_val = std::move(strategies),
      .cost = static_cast<double>(*total_cost),
      .is_optimal = ParseBool(solution_json, "\"proven_optimal\"", false)};
}

}  // namespace spmd
}  // namespace xla

/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/hlo/experimental/auto_sharding/auto_sharding_strategy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_device_mesh.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_option.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_util.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_wrapper.h"
#include "xla/hlo/experimental/auto_sharding/cluster_environment.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/service/call_graph.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/sharding_propagation.h"
#include "xla/shape.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/errors.h"
#include "tsl/platform/statusor.h"

namespace xla {
namespace spmd {

namespace {

std::optional<double> PositiveEnvironmentDouble(const char* name,
                                                bool allow_zero = false) {
  const char* text = std::getenv(name);
  if (text == nullptr || *text == '\0') return std::nullopt;
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(value) ||
      (allow_zero ? value < 0 : value <= 0)) {
    LOG(ERROR) << "Ignoring invalid " << name << "=" << text;
    return std::nullopt;
  }
  return value;
}

bool CalibratedRuntimeModelEnabled() {
  const char* mode = std::getenv("XLA_AUTO_SHARDING_COST_MODEL");
  return mode != nullptr && std::string(mode) == "calibrated";
}

bool IsShardyRepresentable(const HloSharding& sharding) {
  if (sharding.IsTuple()) {
    return absl::c_all_of(sharding.tuple_elements(),
                          IsShardyRepresentable);
  }
  if (sharding.UseNamedShardingLeaf() || !sharding.IsTiled()) {
    return true;
  }
  // StableHLO-to-Shardy import currently requires every explicit device
  // assignment to have an iota/local-mesh factorization.  Filtering with the
  // importer's own predicate keeps layouts such as a normal flattened 2x4
  // mesh, while excluding transposed combined-axis assignments that would
  // otherwise abort after the solver has selected them.
  return AnalyzeTileAssignment(sharding.tile_assignment()).has_value();
}

// Some HLO transformations materialize an iota tile assignment into an
// explicit device list while preserving exactly the same physical layout.
// Shardy currently rejects that serialized form, even when it is merely a
// reshape/transpose of the hardware mesh.  Recover the lost factorization so
// the optimizer and Shardy see the same candidate and the same device mapping.
std::optional<HloSharding> CanonicalizeForShardy(
    const HloSharding& sharding, const DeviceMesh& device_mesh) {
  if (IsShardyRepresentable(sharding)) return sharding;
  if (sharding.IsTuple() || !sharding.IsTiled() ||
      sharding.UseNamedShardingLeaf()) {
    return std::nullopt;
  }

  auto permutation = device_mesh.GetMeshDimPermutationOrderInShardingSpec(
      sharding, /*consider_reverse_device_meshes=*/false);
  if (!permutation.ok()) return std::nullopt;
  std::vector<int> transpose_perm(permutation->begin(), permutation->end());
  TileAssignment assignment(sharding.tile_assignment().dimensions(),
                            device_mesh.dimensions(), transpose_perm);
  HloSharding canonical = [&]() {
    if (!sharding.subgroup_types().empty()) {
      return HloSharding::Subgroup(assignment, sharding.subgroup_types(),
                                   sharding.metadata());
    }
    if (sharding.ReplicateOnLastTileDim()) {
      return HloSharding::PartialTile(assignment, sharding.metadata());
    }
    return HloSharding::Tile(assignment, sharding.metadata());
  }();
  // This is a representation-only repair.  Never alter a candidate's actual
  // device assignment or subgroup semantics to make it importable.
  if (canonical != sharding || !IsShardyRepresentable(canonical)) {
    return std::nullopt;
  }
  return canonical;
}

int64_t CanonicalizeOrRemoveShardyStrategies(StrategyGroup& group,
                                             const DeviceMesh& device_mesh) {
  if (group.is_tuple) {
    int64_t removed = 0;
    for (const std::unique_ptr<StrategyGroup>& child : group.GetChildren()) {
      removed += CanonicalizeOrRemoveShardyStrategies(*child, device_mesh);
    }
    return removed;
  }
  std::vector<std::pair<ShardingStrategy, InputShardings>> kept;
  const auto& inputs = group.GetStrategyInputShardings();
  kept.reserve(inputs.size());
  for (size_t input_index = 0; input_index < inputs.size(); ++input_index) {
    ShardingStrategy strategy =
        group.GetStrategyForInputShardings(input_index);
    std::optional<HloSharding> canonical =
        CanonicalizeForShardy(strategy.output_sharding, device_mesh);
    if (canonical.has_value()) {
      strategy.output_sharding = std::move(*canonical);
      kept.push_back({strategy, inputs[input_index]});
    }
  }
  const int64_t removed = inputs.size() - kept.size();
  if (removed == 0) {
    return 0;
  }
  CHECK(!kept.empty()) << "Shardy canonicalization could not represent any "
                          "strategy for node "
                       << group.node_idx << "\n" << group.ToString();
  group.ClearStrategies();
  for (const auto& [strategy, input_shardings] : kept) {
    group.AddStrategy(strategy, input_shardings);
  }
  return removed;
}

bool IsTransparentRuntimeAnnotation(const HloInstruction& instruction) {
  return instruction.opcode() == HloOpcode::kCustomCall &&
         instruction.custom_call_target() == "Sharding";
}

bool IsLikelyRuntimeFusionIntermediate(const HloInstruction& instruction) {
  if (!instruction.shape().IsArray() || instruction.user_count() != 1) {
    return false;
  }
  bool fusible = instruction.IsElementwise();
  switch (instruction.opcode()) {
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kConcatenate:
    case HloOpcode::kCopy:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kGather:
    case HloOpcode::kIota:
    case HloOpcode::kPad:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kScatter:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      fusible = true;
      break;
    default:
      break;
  }
  if (!fusible) return false;
  const HloInstruction* runtime_user = instruction.users().front();
  while (IsTransparentRuntimeAnnotation(*runtime_user) &&
         runtime_user->user_count() == 1) {
    runtime_user = runtime_user->users().front();
  }
  // A dynamic slice feeding a dot/library call is lowered as an address
  // calculation (dynamic_slice_config), not as a materializing GPU kernel.
  if (instruction.opcode() == HloOpcode::kDynamicSlice &&
      (runtime_user->opcode() == HloOpcode::kDot ||
       runtime_user->opcode() == HloOpcode::kCustomCall)) {
    return true;
  }
  switch (runtime_user->opcode()) {
    case HloOpcode::kAllGather:
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllToAll:
    case HloOpcode::kCall:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kConditional:
    case HloOpcode::kCustomCall:
    case HloOpcode::kDot:
    case HloOpcode::kFusion:
    case HloOpcode::kOutfeed:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kTuple:
    case HloOpcode::kWhile:
      return false;
    default:
      return true;
  }
}

bool HasSeparateGenericKernelCost(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kAfterAll:
    case HloOpcode::kAllGather:
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllToAll:
    case HloOpcode::kBitcast:
    case HloOpcode::kCall:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kConditional:
    case HloOpcode::kConstant:
    case HloOpcode::kConvolution:
    case HloOpcode::kDomain:
    case HloOpcode::kDot:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kParameter:
    case HloOpcode::kRecv:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kSend:
    case HloOpcode::kTuple:
    case HloOpcode::kWhile:
      return false;
    default:
      return true;
  }
}

void AddGenericKernelCosts(const HloInstruction& instruction,
                           StrategyGroup& strategy_group) {
  if (!CalibratedRuntimeModelEnabled() || strategy_group.is_tuple ||
      !instruction.shape().IsArray() ||
      IsTransparentRuntimeAnnotation(instruction) ||
      !HasSeparateGenericKernelCost(instruction.opcode()) ||
      IsLikelyRuntimeFusionIntermediate(instruction)) {
    return;
  }
  const auto bandwidth = PositiveEnvironmentDouble(
      "XLA_AUTO_SHARDING_MEMORY_BANDWIDTH_BYTES_PER_SECOND");
  if (!bandwidth) return;
  const double launch =
      PositiveEnvironmentDouble("XLA_AUTO_SHARDING_KERNEL_LAUNCH_NANOSECONDS",
                                /*allow_zero=*/true)
          .value_or(0.0);
  for (size_t strategy_index = 0;
       strategy_index < strategy_group.GetStrategies().size();
       ++strategy_index) {
    ShardingStrategy& strategy =
        strategy_group.GetStrategy(strategy_index);
    double output_bytes = ByteSizeOfShapeWithSharding(
        instruction.shape(), strategy.output_sharding);
    std::vector<double> operand_bytes(instruction.operand_count(), 0.0);
    const InputShardings& inputs =
        strategy_group.GetInputShardingsForStrategy(strategy_index);
    for (size_t operand_index = 0;
         operand_index < instruction.operand_count(); ++operand_index) {
      const Shape& shape = instruction.operand(operand_index)->shape();
      if (!shape.IsArray()) continue;
      if (operand_index < inputs.shardings.size() &&
          inputs.shardings[operand_index].has_value()) {
        operand_bytes[operand_index] = ByteSizeOfShapeWithSharding(
            shape, *inputs.shardings[operand_index]);
      } else {
        operand_bytes[operand_index] = ByteSizeOfShape(shape);
      }
    }
    // Access-limiting operations touch a window of their data operand, not
    // the complete logical buffer.  This same rule is applied to final HLO by
    // analyze_postcompiled_cost.py and prevents token slices/gathers from
    // dominating the solver objective.
    switch (instruction.opcode()) {
      case HloOpcode::kDynamicSlice:
      case HloOpcode::kSlice:
      case HloOpcode::kGather:
        if (!operand_bytes.empty()) {
          operand_bytes[0] = std::min(operand_bytes[0], output_bytes);
        }
        break;
      case HloOpcode::kDynamicUpdateSlice:
        if (operand_bytes.size() >= 2) {
          // Buffer assignment aliases the base/result; only the update window
          // is read and written by the generated kernel.
          operand_bytes[0] = 0.0;
          output_bytes = std::min(output_bytes, operand_bytes[1]);
        }
        break;
      default:
        break;
    }
    const double bytes = output_bytes + std::accumulate(
        operand_bytes.begin(), operand_bytes.end(), 0.0);
    strategy.compute_cost += launch + 1e9 * bytes / *bandwidth;
  }
}

}  // namespace

void EnumerateHelper(std::function<void(const DimMap&)> split_func,
                     int tensor_rank, int current_mesh_dim_idx,
                     const std::vector<int>& unassigned_mesh_dims,
                     const DimMap& current_dim_map,
                     bool allow_mixed_mesh_shape) {
  if (current_mesh_dim_idx == unassigned_mesh_dims.size()) {
    split_func(current_dim_map);
    return;
  }
  // Current mesh dim is not assigned to any tensor dim
  EnumerateHelper(split_func, tensor_rank, current_mesh_dim_idx + 1,
                  unassigned_mesh_dims, current_dim_map,
                  allow_mixed_mesh_shape);

  for (int i = 0; i < tensor_rank; ++i) {
    DimMap updated_dim_map = current_dim_map;
    if (!updated_dim_map[i].empty() && !allow_mixed_mesh_shape) {
      continue;
    }
    updated_dim_map[i].insert(unassigned_mesh_dims[current_mesh_dim_idx]);
    EnumerateHelper(split_func, tensor_rank, current_mesh_dim_idx + 1,
                    unassigned_mesh_dims, updated_dim_map,
                    allow_mixed_mesh_shape);
  }
}

// Map tensor dims from [0, tensor_shape.dimensions_size() - 1] to (atmost one
// or more, depending on the value of allow_mixed_mesh_shape) mesh dims.
void Enumerate(std::function<void(const DimMap&)> split_func,
               int64_t tensor_rank,
               const std::vector<int>& unassigned_mesh_dims,
               bool allow_mixed_mesh_shape) {
  EnumerateHelper(split_func, tensor_rank, /*current_mesh_dim_idx=*/0,
                  unassigned_mesh_dims,
                  /*current_dim_map=*/{}, allow_mixed_mesh_shape);
}

bool LeafVectorsAreConsistent(const std::vector<ShardingStrategy>& one,
                              const std::vector<ShardingStrategy>& two) {
  if (one.size() != two.size()) return false;
  for (size_t sid = 0; sid < one.size(); ++sid) {
    const bool invalid_strategy_one = (one[sid].compute_cost >= kInfinityCost);
    const bool invalid_strategy_two = (two[sid].compute_cost >= kInfinityCost);
    if (invalid_strategy_one != invalid_strategy_two) return false;
  }
  return true;
}

std::optional<HloSharding> ConstructImprovedSharding(
    HloSharding from, const HloSharding& to_improved,
    const Shape& to_improved_shape, bool may_combine_partial_sharding,
    bool allow_aggressive_resharding) {
  return hlo_sharding_util::ReturnImprovedShardingImpl(
      from, &to_improved, to_improved_shape, may_combine_partial_sharding,
      allow_aggressive_resharding);
}

std::pair<HloSharding, double>
ComputeSliceShardingAndCommunicationCostFromOperand(
    const HloSharding& input_spec, const Shape& old_shape,
    const Shape& new_shape, const DeviceMesh& device_mesh,
    const ClusterEnvironment& cluster_env) {
  if (input_spec.IsReplicated()) {
    return std::make_pair(input_spec, 0);
  }

  CHECK(old_shape.IsArray());

  absl::StatusOr<std::vector<int64_t>> mesh_axes_or =
      device_mesh.GetMeshDimPermutationOrderInShardingSpec(
          input_spec, /*consider_reverse_device_meshes=*/true);
  CHECK_OK(mesh_axes_or.status());
  const std::vector<int64_t>& mesh_axes = *mesh_axes_or;

  std::vector<int64_t> mesh_dims_for_communication;
  std::vector<int64_t> tensor_dims;
  std::vector<std::vector<int64_t>> mesh_dims;
  int64_t mesh_axis_index = 0;
  for (size_t i = 0; i < new_shape.dimensions().size(); ++i) {
    if (input_spec.dimension(i) == 1) {
      continue;
    }
    std::vector<int64_t> mesh_dims_for_tensor_dim;
    int64_t mesh_dim_product = 1;
    do {
      CHECK_LT(mesh_axis_index, mesh_axes.size());
      const int64_t mesh_dim = mesh_axes[mesh_axis_index++];
      mesh_dims_for_tensor_dim.push_back(mesh_dim);
      mesh_dim_product *= device_mesh.dim(mesh_dim);
    } while (mesh_dim_product < input_spec.dimension(i));
    CHECK_EQ(mesh_dim_product, input_spec.dimension(i));

    tensor_dims.push_back(i);
    mesh_dims.push_back(mesh_dims_for_tensor_dim);
    if (new_shape.dimensions(i) != old_shape.dimensions(i)) {
      mesh_dims_for_communication.insert(mesh_dims_for_communication.end(),
                                         mesh_dims_for_tensor_dim.begin(),
                                         mesh_dims_for_tensor_dim.end());
    }
  }

  // When input_spec shards one or more or the sliced tensor dimensions, we
  // might be required to perform some collective communication. In the worst
  // case, the sliced output would be available on one machine, which we would
  // need to then re-shard across the devices per result. We approximate the
  // cost for this operation by adding up the ReduceScatter cost across the mesh
  // dimensions that shard sliced tensor dimensions.
  const HloSharding& result =
      Tile(new_shape, tensor_dims, mesh_dims, device_mesh);
  double num_bytes_to_transfer = ByteSizeOfShape(new_shape);
  double communication_cost = 0;
  for (size_t i = 0; i < mesh_dims_for_communication.size(); ++i) {
    int64_t mesh_dim = mesh_dims_for_communication[i];
    num_bytes_to_transfer /= device_mesh.dim(mesh_dim);
    communication_cost +=
        cluster_env.ReduceScatterCost(num_bytes_to_transfer, mesh_dim);
  }
  return std::make_pair(result, communication_cost);
}

// Generates strategies for scatter ops, given the shardings for its operands.
// This implementation is a simplified/modified version of the handling of
// scatter ops in ShardingPropagation::InferShardingFromOperands. This
// implementation currently does not support tuple-shaped scatter ops (nor did
// the original implementation), but it should be easy to generalize if needed.
void GenerateScatterShardingFromOperands(
    const HloScatterInstruction* scatter, const HloSharding& data_sharding,
    const HloSharding& update_sharding, const CallGraph& call_graph,
    absl::FunctionRef<void(const HloSharding& data_sharding,
                           const HloSharding& indices_sharding,
                           const HloSharding& update_sharding,
                           const HloSharding& scatter_sharding)>
        yield_sharding) {
  std::vector<HloSharding> scatter_shardings;
  auto scatter_shardings_insert = [&](const HloSharding& sharding) {
    const auto it =
        std::find(scatter_shardings.begin(), scatter_shardings.end(), sharding);
    if (it == scatter_shardings.end()) scatter_shardings.push_back(sharding);
  };
  CHECK_EQ(scatter->scatter_operand_count(), 1);

  const HloSharding& indices_sharding =
      hlo_sharding_util::ScatterIndexShardingFromUpdate(update_sharding,
                                                        scatter);

  scatter_shardings_insert(data_sharding);
  if (std::optional<HloSharding> maybe_from_update =
          hlo_sharding_util::ScatterOutputShardingFromUpdate(update_sharding,
                                                             *scatter)) {
    scatter_shardings_insert(*maybe_from_update);
  }

  std::optional<hlo_sharding_util::GatherScatterDims> scatter_parallel_dims =
      hlo_sharding_util::GetScatterParallelBatchDims(*scatter, call_graph);
  if (!scatter_parallel_dims) {
    for (const HloSharding& sharding : scatter_shardings) {
      yield_sharding(data_sharding, indices_sharding, update_sharding,
                     sharding);
    }
    return;
  }

  // Infer output sharding from scatter operand sharding.
  const Shape& shape = scatter->shape();
  scatter_shardings_insert(
      hlo_sharding_util::InferGatherScatterParallelShardingFromOperandSharding(
          data_sharding, shape,
          absl::MakeConstSpan(scatter_parallel_dims->operand_dims),
          absl::MakeConstSpan(scatter_parallel_dims->operand_dims)));

  // Infer output sharding from scatter indices sharding.
  scatter_shardings_insert(
      hlo_sharding_util::InferGatherScatterParallelShardingFromOperandSharding(
          indices_sharding, shape,
          absl::MakeConstSpan(scatter_parallel_dims->indices_dims),
          absl::MakeConstSpan(scatter_parallel_dims->operand_dims)));

  // Infer output sharding from scatter update sharding.
  scatter_shardings_insert(
      hlo_sharding_util::InferGatherScatterParallelShardingFromOperandSharding(
          update_sharding, shape,
          absl::MakeConstSpan(scatter_parallel_dims->output_dims),
          absl::MakeConstSpan(scatter_parallel_dims->operand_dims)));

  for (const HloSharding& scatter_sharding : scatter_shardings) {
    yield_sharding(data_sharding, indices_sharding, update_sharding,
                   scatter_sharding);
  }
}

// NOLINTBEGIN(readability/fn_size)
// TODO(zhuohan): Decompose this function into smaller pieces
absl::StatusOr<std::tuple<StrategyMap, StrategyGroups, AssociativeDotPairs>>
BuildStrategyAndCost(
    const HloInstructionSequence& sequence, const HloModule* module,
    const absl::flat_hash_set<const HloInstruction*>& instructions_to_shard,
    const absl::flat_hash_map<const HloInstruction*, int64_t>&
        instruction_execution_counts,
    const InstructionDepthMap& depth_map, const AliasMap& alias_map,
    const ClusterEnvironment& cluster_env, AutoShardingOption& option,
    const CallGraph& call_graph, const HloCostAnalysis& hlo_cost_analysis,
    bool trying_multiple_mesh_shapes,
    const absl::flat_hash_map<const HloInstruction*, HloSharding>&
        sharding_propagation_solution) {
  // const DeviceMesh& device_mesh = cluster_env.device_mesh_;
  StrategyMap strategy_map;
  // This map stores all of the trimmed strategies due to user specified
  // sharding. The key is the instruction id, the value is the strategies. This
  // is useful when the operand is forced to use a user sharding, and the op
  // doesn't need to strictly follow it. We restore the trimmed strategies in
  // this situation.
  StableMap<int64_t, std::vector<ShardingStrategy>> pretrimmed_strategy_map;
  StrategyGroups strategy_groups;
  AssociativeDotPairs associative_dot_pairs;
  int64_t propagated_sources_found = 0;
  int64_t propagated_leaves_added = 0;
  int64_t propagated_leaves_already_present = 0;
  int64_t propagated_leaves_following = 0;
  int64_t propagated_nonarray_leaves = 0;
  int64_t shardy_unrepresentable_strategies = 0;

  const std::vector<HloInstruction*>& instructions = sequence.instructions();

  // The legacy objective uses a synthetic all-reduce-sized penalty to steer
  // tensors away from replication. It is not work performed by the emitted
  // executable, so mixing it into a calibrated nanosecond objective creates
  // a plan-dependent timing error. Real local compute and resharding costs
  // still account for replicated strategies.
  const char* cost_model = std::getenv("XLA_AUTO_SHARDING_COST_MODEL");
  const double replicated_penalty =
      cost_model != nullptr && std::string(cost_model) == "calibrated"
          ? 0.0
          : cluster_env.GetDefaultReplicatedPenalty();

  int64_t max_depth = -1;
  for (auto iter : depth_map) {
    max_depth = std::max(max_depth, iter.second);
  }

  absl::flat_hash_map<const HloInstruction*, const HloInstruction*>
      while_body_args_to_input_tuple;
  // Register strategies and their costs for each instruction.
  for (size_t instruction_id = 0; instruction_id < instructions.size();
       ++instruction_id) {
    const HloInstruction* ins = instructions[instruction_id];
    VLOG(2) << "instruction_id = " << instruction_id << ": "
            << ToAdaptiveString(ins);
    std::unique_ptr<StrategyGroup> strategy_group;

    if (!instructions_to_shard.contains(ins)) {
      VLOG(2) << "  Manually sharded;";
      strategy_group = HandleManuallyShardedInstruction(
          ins, ins->shape(), instruction_id, strategy_groups, strategy_map);
      XLA_VLOG_LINES(2,
                     absl::StrCat("strategies:\n", strategy_group->ToString()));
      strategy_map[ins] = std::move(strategy_group);
      continue;
    }

    HloOpcode opcode = ins->opcode();

    bool only_allow_divisible;
    if (IsEntryComputationInputOrOutput(module, ins)) {
      // With IsEntryComputationInputOrOutput(module, ins) == true, entry
      // computation's root instruction may still be unevenly sharded because it
      // usually "follows" other instruction's sharding. If the instruction it
      // follows is an intermediate instruction, it may be able to choose
      // unevenly sharded strategiyes. Usually if we constraint input's sharding
      // strategies, outputs would be constrained as well, but if outputs are
      // still unevely sharded in some cases, we need to fix the implementation
      // in auto sharding.
      only_allow_divisible = option.only_allow_divisible_input_output;
    } else {
      only_allow_divisible = option.only_allow_divisible_intermediate;
    }

    bool is_follow_necessary_for_correctness = false;
    switch (opcode) {
      case HloOpcode::kParameter: {
        if (auto it = while_body_args_to_input_tuple.find(ins);
            it != while_body_args_to_input_tuple.end()) {
          const HloInstruction* while_input_tuple = it->second;
          const StrategyGroup* while_input_tuple_strategy_group =
              strategy_map.at(while_input_tuple).get();

          VLOG(5) << "Following while input " << while_input_tuple->name();
          strategy_group = CreateTupleStrategyGroup(instruction_id);
          // We use this following relationship to ensure that the input tuple
          // of the while loop, and the parameter of the body of that while
          // loop. Therefore, this followinf relationship is necessary for
          // correctness, and is not merely an optimization.
          is_follow_necessary_for_correctness = true;
          for (size_t i = 0; i < ins->shape().tuple_shapes().size(); ++i) {
            std::unique_ptr<StrategyGroup> child_strategies =
                MaybeFollowInsStrategyGroup(
                    *while_input_tuple_strategy_group->GetChildren()[i],
                    ins->shape().tuple_shapes().at(i), instruction_id,
                    strategy_groups, cluster_env, pretrimmed_strategy_map);
            child_strategies->tuple_element_idx = i;
            strategy_group->AddChild(std::move(child_strategies));
          }
          break;
        }
        strategy_group =
            CreateAllStrategiesGroup(
                ins, ins->shape(), instruction_id, strategy_groups, cluster_env,
                strategy_map, option, replicated_penalty, call_graph,
                only_allow_divisible, option.allow_replicated_parameters,
                /* create_partially_replicated_strategies */ true)
                .value();
        break;
      }
      case HloOpcode::kRngBitGenerator:
      case HloOpcode::kRng: {
        strategy_group =
            CreateAllStrategiesGroup(
                ins, ins->shape(), instruction_id, strategy_groups, cluster_env,
                strategy_map, option, replicated_penalty, call_graph,
                only_allow_divisible, option.allow_replicated_parameters,
                /* create_partially_replicated_strategies */ true)
                .value();
        break;
      }
      case HloOpcode::kConstant: {
        strategy_group = CreateLeafStrategyGroupWithoutInNodes(instruction_id,
                                                               strategy_groups);
        AddReplicatedStrategy(ins, ins->shape(), cluster_env, strategy_map, 0,
                              {}, *strategy_group);
        break;
      }
      case HloOpcode::kGetDimensionSize: {
        strategy_group = CreateLeafStrategyGroupWithoutInNodes(instruction_id,
                                                               strategy_groups);
        AddReplicatedStrategy(ins, ins->shape(), cluster_env, strategy_map, 0,
                              {}, *strategy_group);
        break;
      }
      case HloOpcode::kScatter: {
        strategy_group = CreateLeafStrategyGroup(instruction_id, ins,
                                                 strategy_map, strategy_groups);
        auto add_scatter_sharding = [&](const HloSharding& data_sharding,
                                        const HloSharding& indices_sharding,
                                        const HloSharding& update_sharding,
                                        const HloSharding& scatter_sharding) {
          std::string name = ToStringSimple(scatter_sharding);
          double compute_cost = 0, communication_cost = 0;
          double memory_cost =
              ByteSizeOfShapeWithSharding(ins->shape(), scatter_sharding);

          InputShardings input_shardings_optional(
              {name, {data_sharding, indices_sharding, update_sharding}});
          std::pair<ReshardingCosts, ReshardingCosts> resharding_costs =
              GenerateReshardingCostsAndMissingShardingsForAllOperands(
                  ins, scatter_sharding, strategy_map, cluster_env, call_graph,
                  input_shardings_optional);

          strategy_group->AddStrategy(
              ShardingStrategy({scatter_sharding, compute_cost,
                                communication_cost, memory_cost,
                                std::move(resharding_costs.first),
                                std::move(resharding_costs.second)}),
              input_shardings_optional);
        };

        const HloScatterInstruction* scatter = Cast<HloScatterInstruction>(ins);
        const HloInstruction* scatter_data = scatter->scatter_operands()[0];
        const HloInstruction* scatter_update = scatter->scatter_updates()[0];

        ForEachInCartesianProduct<ShardingStrategy>(
            {strategy_map.at(scatter_data)->GetStrategies(),
             strategy_map.at(scatter_update)->GetStrategies()},
            [&](const std::vector<ShardingStrategy>& operand_shardings) {
              GenerateScatterShardingFromOperands(
                  scatter, operand_shardings[0].output_sharding,
                  operand_shardings[1].output_sharding, call_graph,
                  add_scatter_sharding);
            });

        break;
      }
      case HloOpcode::kGather: {
        strategy_group = CreateLeafStrategyGroup(instruction_id, ins,
                                                 strategy_map, strategy_groups);
        const HloInstruction* data = ins->operand(0);
        const HloInstruction* indices = ins->operand(1);
        const Shape& gather_shape = ins->shape();

        const StrategyGroup* data_strategy_group = strategy_map.at(data).get();
        const StrategyGroup* indices_strategy_group =
            strategy_map.at(indices).get();

        auto add_sharding_strategy = [&](const HloSharding& data_sharding,
                                         const HloSharding& indices_sharding,
                                         const HloSharding& output_sharding) {
          if (output_sharding.IsReplicated()) {
            return;
          }
          double compute_cost = 0, communication_cost = 0;
          double memory_cost =
              ByteSizeOfShapeWithSharding(gather_shape, output_sharding);
          InputShardings input_shardings_optional(
              {output_sharding.ToString(), {data_sharding, indices_sharding}});
          std::pair<ReshardingCosts, ReshardingCosts> resharding_costs =
              GenerateReshardingCostsAndMissingShardingsForAllOperands(
                  ins, output_sharding, strategy_map, cluster_env, call_graph,
                  input_shardings_optional);

          strategy_group->AddStrategy(
              ShardingStrategy({output_sharding, compute_cost,
                                communication_cost, memory_cost,
                                std::move(resharding_costs.first),
                                std::move(resharding_costs.second)}),
              input_shardings_optional);
        };

        for (const ShardingStrategy& indices_strategy :
             indices_strategy_group->GetStrategies()) {
          const HloSharding& indices_spec = indices_strategy.output_sharding;
          const HloSharding& indices_to_combine_spec =
              hlo_sharding_util::GatherOutputShardingFromIndex(indices_spec,
                                                               ins);
          if (std::optional<HloSharding> data_spec =
                  hlo_sharding_util::GatherOperandShardingFromOutput(
                      indices_to_combine_spec, *ins, call_graph)) {
            add_sharding_strategy(*data_spec, indices_spec,
                                  indices_to_combine_spec);
          } else {
            add_sharding_strategy(HloSharding::Replicate(), indices_spec,
                                  indices_to_combine_spec);
          }

          for (const ShardingStrategy& data_strategy :
               data_strategy_group->GetStrategies()) {
            const HloSharding& data_spec = data_strategy.output_sharding;
            auto gather_parallel_dims =
                hlo_sharding_util::GetGatherParallelBatchDims(*ins, call_graph);
            HloSharding output_spec = indices_to_combine_spec;
            if (gather_parallel_dims) {
              // Infer output sharding from scatter operand sharding.
              if (!data_spec.IsSingleDevice()) {
                const HloSharding to_merge = hlo_sharding_util::
                    InferGatherScatterParallelShardingFromOperandSharding(
                        data_spec, gather_shape,
                        absl::MakeConstSpan(gather_parallel_dims->operand_dims),
                        absl::MakeConstSpan(gather_parallel_dims->output_dims));
                if (std::optional<HloSharding> improved_spec =
                        ConstructImprovedSharding(
                            to_merge, output_spec, gather_shape,
                            /*may_combine_partial_sharding=*/true,
                            /*allow_aggressive_resharding=*/false)) {
                  output_spec = *improved_spec;
                  add_sharding_strategy(data_spec, indices_spec, output_spec);
                }
              }
              // Infer output sharding from scatter indices sharding.
              if (!indices_spec.IsSingleDevice()) {
                const HloSharding to_merge = hlo_sharding_util::
                    InferGatherScatterParallelShardingFromOperandSharding(
                        indices_spec, gather_shape,
                        absl::MakeConstSpan(gather_parallel_dims->indices_dims),
                        absl::MakeConstSpan(gather_parallel_dims->output_dims));
                if (std::optional<HloSharding> improved_spec =
                        ConstructImprovedSharding(
                            to_merge, output_spec, gather_shape,
                            /*may_combine_partial_sharding=*/true,
                            /*allow_aggressive_resharding=*/false)) {
                  output_spec = *improved_spec;
                  add_sharding_strategy(data_spec, indices_spec, output_spec);
                }
              }
            }

            absl::Span<const int64_t> operand_parallel_dims;
            if (gather_parallel_dims) {
              operand_parallel_dims =
                  absl::MakeConstSpan(gather_parallel_dims->operand_dims);
            }
            HloSharding filtered_operand_sharding =
                hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(
                    data_spec, operand_parallel_dims);
            std::optional<HloSharding> maybe_from_data = hlo_sharding_util::
                GatherOutputShardingFromOperandOperandPassthroughDimensions(
                    filtered_operand_sharding, *ins);

            if (!maybe_from_data) {
              continue;
            }

            if (std::optional<HloSharding> improved_spec =
                    ConstructImprovedSharding(
                        *maybe_from_data, output_spec, gather_shape,
                        /*may_combine_partial_sharding=*/true,
                        /*allow_aggressive_resharding=*/false)) {
              output_spec = *improved_spec;
              add_sharding_strategy(data_spec, indices_spec, output_spec);
            }
          }
        }
        AddReplicatedStrategy(ins, ins->shape(), cluster_env, strategy_map, 0,
                              /*operands_to_consider_all_strategies_for=*/{},
                              *strategy_group);
        break;
      }
      case HloOpcode::kBroadcast: {
        strategy_group =
            CreateAllStrategiesGroup(
                ins, ins->shape(), instruction_id, strategy_groups, cluster_env,
                strategy_map, option, replicated_penalty, call_graph,
                only_allow_divisible,
                /* create_replicated_strategies */ true,
                /* create_partially_replicated_strategies */ true)
                .value();
        break;
      }
      case HloOpcode::kReshape: {
        strategy_group = CreateReshapeStrategies(
            instruction_id, ins, strategy_map, cluster_env,
            only_allow_divisible, replicated_penalty, option, strategy_groups,
            call_graph);
        break;
      }
      case HloOpcode::kTranspose:
      case HloOpcode::kReverse: {
        strategy_group = CreateLeafStrategyGroup(instruction_id, ins,
                                                 strategy_map, strategy_groups);

        const HloInstruction* operand = ins->operand(0);

        // Create follow strategies
        const StrategyGroup& src_strategy_group = *strategy_map.at(operand);
        CHECK(!src_strategy_group.is_tuple);
        strategy_group->following = &src_strategy_group;

        for (const auto& strategy : src_strategy_group.GetStrategies()) {
          HloSharding output_spec = Undefined();
          const HloSharding& input_spec = strategy.output_sharding;
          if (opcode == HloOpcode::kTranspose) {
            output_spec = hlo_sharding_util::TransposeSharding(
                input_spec, ins->dimensions());
          } else {
            output_spec = hlo_sharding_util::ReverseSharding(input_spec,
                                                             ins->dimensions());
          }

          std::string name = ToStringSimple(output_spec);
          double compute_cost = 0, communication_cost = 0;
          double memory_cost =
              ByteSizeOfShapeWithSharding(ins->shape(), output_spec);
          std::vector<double> communication_resharding_costs =
              CommunicationReshardingCostVector(src_strategy_group,
                                                operand->shape(), input_spec,
                                                cluster_env);
          std::vector<double> memory_resharding_costs =
              MemoryReshardingCostVector(src_strategy_group, operand->shape(),
                                         input_spec, cluster_env);
          strategy_group->AddStrategy(
              ShardingStrategy({output_spec,
                                compute_cost,
                                communication_cost,
                                memory_cost,
                                {communication_resharding_costs},
                                {memory_resharding_costs}}),
              {name, {input_spec}});
        }
        break;
      }
      case HloOpcode::kPad:
      case HloOpcode::kSlice:
      case HloOpcode::kConcatenate:  // TODO(zhuohan): revisit concatenate
      case HloOpcode::kDynamicSlice:
      case HloOpcode::kDynamicUpdateSlice:
      case HloOpcode::kReduceWindow:
      case HloOpcode::kSelectAndScatter: {
        strategy_group = CreateLeafStrategyGroup(instruction_id, ins,
                                                 strategy_map, strategy_groups);
        int64_t follow_idx;
        switch (opcode) {
          // TODO(yuemmawang) Re-evaluate the follow_idx choices for the
          // following 3.
          case HloOpcode::kPad:
          case HloOpcode::kReduceWindow:
          case HloOpcode::kSelectAndScatter:
          case HloOpcode::kConcatenate:
            // Follow the operand according to the follow heuristics
            follow_idx = ChooseOperandToFollow(strategy_map, depth_map,
                                               alias_map, max_depth, ins)
                             .first;
            break;
          // The following types are better to follow the first operand.
          case HloOpcode::kSlice:
          case HloOpcode::kDynamicSlice:
          case HloOpcode::kDynamicUpdateSlice:
            follow_idx = 0;
            break;
          default:
            LOG(FATAL) << "Selecting follow index encounters an unhandled "
                          "instruction type: " +
                              ins->ToShortString();
        }
        // Create follow strategies
        const HloInstruction* operand = ins->operand(follow_idx);
        StrategyGroup* src_strategy_group = strategy_map.at(operand).get();
        CHECK(!src_strategy_group->is_tuple);
        strategy_group->following = src_strategy_group;

        for (const auto& strategy : src_strategy_group->GetStrategies()) {
          std::optional<HloSharding> output_spec;
          const HloSharding& input_spec = strategy.output_sharding;

          double compute_cost = 0, communication_cost = 0;
          // Find output shardings.
          switch (opcode) {
            case HloOpcode::kSlice: {
              // When solve_nd_sharding_iteratively is true, in some cases, we
              // can have 1D shardings where the total number of tiles is larger
              // than the number of elements in the partial mesh (and is
              // actually equal to the number of devices in the original
              // mesh). Below, we use the correct mesh depending on the number
              // of elements in the 1D sharding.
              bool is_1d_sharding = VectorGreaterThanOneElementCount(
                                        input_spec.dimensions()) == 1;
              // A single tensor dimension can be tiled by multiple physical
              // mesh axes (for example 8-way over a 2x4 mesh).  Prefer the
              // physical mesh whenever it can represent the tile assignment;
              // flatten only genuinely one-axis layouts.
              const bool maps_to_current_mesh =
                  cluster_env.device_mesh_
                      .GetMeshDimPermutationOrderInShardingSpec(
                          input_spec,
                          /*consider_reverse_device_meshes=*/true)
                      .ok();
              const bool maps_to_original_mesh =
                  cluster_env.original_device_mesh_
                      .GetMeshDimPermutationOrderInShardingSpec(
                          input_spec,
                          /*consider_reverse_device_meshes=*/true)
                      .ok();
              if (maps_to_current_mesh) {
                std::pair<HloSharding, double>
                    output_spec_and_communication_cost =
                        ComputeSliceShardingAndCommunicationCostFromOperand(
                            input_spec, operand->shape(), ins->shape(),
                            cluster_env.device_mesh_, cluster_env);
                output_spec = output_spec_and_communication_cost.first;
                communication_cost = output_spec_and_communication_cost.second;
              } else if (maps_to_original_mesh) {
                std::pair<HloSharding, double>
                    output_spec_and_communication_cost =
                        ComputeSliceShardingAndCommunicationCostFromOperand(
                            input_spec, operand->shape(), ins->shape(),
                            cluster_env.original_device_mesh_, cluster_env);
                output_spec = output_spec_and_communication_cost.first;
                communication_cost = output_spec_and_communication_cost.second;
              } else if (is_1d_sharding &&
                  input_spec.TotalNumTiles() ==
                      cluster_env.device_mesh_1d_.num_elements()) {
                std::pair<HloSharding, double>
                    output_spec_and_communication_cost =
                        ComputeSliceShardingAndCommunicationCostFromOperand(
                            input_spec, operand->shape(), ins->shape(),
                            cluster_env.device_mesh_1d_, cluster_env);
                output_spec = output_spec_and_communication_cost.first;
                communication_cost = output_spec_and_communication_cost.second;
              } else if (is_1d_sharding) {
                CHECK_EQ(input_spec.TotalNumTiles(),
                         cluster_env.original_device_mesh_1d_.num_elements());
                std::pair<HloSharding, double>
                    output_spec_and_communication_cost =
                        ComputeSliceShardingAndCommunicationCostFromOperand(
                            input_spec, operand->shape(), ins->shape(),
                            cluster_env.original_device_mesh_1d_, cluster_env);
                output_spec = output_spec_and_communication_cost.first;
                communication_cost = output_spec_and_communication_cost.second;
              } else {
                std::pair<HloSharding, double>
                    output_spec_and_communication_cost =
                        ComputeSliceShardingAndCommunicationCostFromOperand(
                            input_spec, operand->shape(), ins->shape(),
                            cluster_env.device_mesh_, cluster_env);
                output_spec = output_spec_and_communication_cost.first;
                communication_cost = output_spec_and_communication_cost.second;
              }
              break;
            }
            case HloOpcode::kPad:
            case HloOpcode::kConcatenate:
            case HloOpcode::kDynamicSlice:
            case HloOpcode::kDynamicUpdateSlice:
              output_spec = PropagateDimwiseSharding(
                  input_spec, operand->shape(), ins->shape());
              break;
            case HloOpcode::kReduceWindow:
            case HloOpcode::kSelectAndScatter:
              output_spec = PropagateReduceWindowSharding(
                  input_spec, operand->shape(), ins->window());
              break;
            default:
              LOG(FATAL) << "Unhandled instruction: " + ins->ToString();
          }

          // Get a list of input shardings, each corresponds to an operand.
          InputShardings input_shardings;
          for (int64_t k = 0; k < ins->operand_count(); ++k) {
            if (k == follow_idx ||
                ToString(ins->operand(k)->shape().dimensions()) ==
                    ToString(operand->shape().dimensions())) {
              input_shardings.shardings.push_back(input_spec);
            } else {
              input_shardings.shardings.push_back(std::nullopt);
            }
          }
          if (!output_spec.has_value()) {
            continue;
          }

          std::string name = ToStringSimple(*output_spec);
          double memory_cost =
              ByteSizeOfShapeWithSharding(ins->shape(), output_spec);
          std::pair<ReshardingCosts, ReshardingCosts> resharding_costs =
              GenerateReshardingCostsAndMissingShardingsForAllOperands(
                  ins, *output_spec, strategy_map, cluster_env, call_graph,
                  input_shardings);

          strategy_group->AddStrategy(
              ShardingStrategy({*output_spec, compute_cost, communication_cost,
                                memory_cost, std::move(resharding_costs.first),
                                std::move(resharding_costs.second)}),
              {name, {input_spec}});
        }

        if (strategy_group->GetStrategies().empty()) {
          strategy_group->following = nullptr;
          AddReplicatedStrategy(ins, ins->shape(), cluster_env, strategy_map, 0,
                                {}, *strategy_group);
        }
        break;
      }
      case HloOpcode::kOptimizationBarrier: {
        const auto& operand_strategy_group = *strategy_map.at(ins->operand(0));
        strategy_group = MaybeFollowInsStrategyGroup(
            operand_strategy_group, ins->shape(), instruction_id,
            strategy_groups, cluster_env, pretrimmed_strategy_map);
        break;
      }
      case HloOpcode::kBitcast: {
        if (ins->shape() == ins->operand(0)->shape()) {
          strategy_group = CreateElementwiseOperatorStrategies(
              instruction_id, ins, strategy_map, cluster_env, depth_map,
              alias_map, pretrimmed_strategy_map, max_depth, strategy_groups,
              associative_dot_pairs);
        } else {
          strategy_group = CreateReshapeStrategies(
              instruction_id, ins, strategy_map, cluster_env,
              only_allow_divisible, replicated_penalty, option, strategy_groups,
              call_graph);
        }
        break;
      }
      // Unary elementwise operations.
      case HloOpcode::kAbs:
      case HloOpcode::kRoundNearestAfz:
      case HloOpcode::kRoundNearestEven:
      case HloOpcode::kCeil:
      case HloOpcode::kClz:
      case HloOpcode::kConvert:
      case HloOpcode::kBitcastConvert:
      case HloOpcode::kCopy:
      case HloOpcode::kCos:
      case HloOpcode::kErf:
      case HloOpcode::kExp:
      case HloOpcode::kExpm1:
      case HloOpcode::kFloor:
      case HloOpcode::kImag:
      case HloOpcode::kIsFinite:
      case HloOpcode::kLog:
      case HloOpcode::kLog1p:
      case HloOpcode::kNot:
      case HloOpcode::kNegate:
      case HloOpcode::kPopulationCount:
      case HloOpcode::kReal:
      case HloOpcode::kReducePrecision:
      case HloOpcode::kRsqrt:
      case HloOpcode::kLogistic:
      case HloOpcode::kSign:
      case HloOpcode::kSin:
      case HloOpcode::kSqrt:
      case HloOpcode::kCbrt:
      case HloOpcode::kTan:
      case HloOpcode::kTanh:
      // Binary elementwise operations
      case HloOpcode::kAdd:
      case HloOpcode::kAtan2:
      case HloOpcode::kCompare:
      case HloOpcode::kComplex:
      case HloOpcode::kDivide:
      case HloOpcode::kMaximum:
      case HloOpcode::kMinimum:
      case HloOpcode::kMultiply:
      case HloOpcode::kPower:
      case HloOpcode::kRemainder:
      case HloOpcode::kSubtract:
      case HloOpcode::kAnd:
      case HloOpcode::kOr:
      case HloOpcode::kXor:
      case HloOpcode::kShiftLeft:
      case HloOpcode::kShiftRightArithmetic:
      case HloOpcode::kShiftRightLogical:
      case HloOpcode::kStochasticConvert:
      // Ternary elementwise operations.
      case HloOpcode::kSelect:
      case HloOpcode::kClamp: {
        strategy_group = CreateElementwiseOperatorStrategies(
            instruction_id, ins, strategy_map, cluster_env, depth_map,
            alias_map, pretrimmed_strategy_map, max_depth, strategy_groups,
            associative_dot_pairs);
        break;
      }
      case HloOpcode::kReduce: {
        TF_ASSIGN_OR_RETURN(
            std::unique_ptr<StrategyGroup> new_strategy_group,
            FollowReduceStrategy(
                ins, ins->shape(), ins->operand(0), ins->operand(1),
                instruction_id, strategy_map, strategy_groups, cluster_env,
                option.allow_mixed_mesh_shape, !trying_multiple_mesh_shapes));
        strategy_group = std::move(new_strategy_group);
        break;
      }
      case HloOpcode::kDot: {
        TF_RETURN_IF_ERROR(HandleDot(
            strategy_group, strategy_groups, strategy_map, ins, instruction_id,
            sequence, hlo_cost_analysis, cluster_env, option, call_graph,
            sharding_propagation_solution));

        if (option.allow_recompute_heavy_op) {
          AddReplicatedStrategy(
              ins, ins->shape(), cluster_env, strategy_map,
              GetDotConvReplicationPenalty(ins, instruction_id, /* window */ 10,
                                           sequence, hlo_cost_analysis),
              {}, *strategy_group);
        }
        break;
      }
      case HloOpcode::kConvolution: {
        TF_RETURN_IF_ERROR(HandleConv(
            strategy_group, strategy_groups, strategy_map, ins, instruction_id,
            sequence, hlo_cost_analysis, cluster_env, option, call_graph,
            sharding_propagation_solution));
        if (option.allow_recompute_heavy_op) {
          AddReplicatedStrategy(
              ins, ins->shape(), cluster_env, strategy_map,
              GetDotConvReplicationPenalty(ins, instruction_id, /* window */ 10,
                                           sequence, hlo_cost_analysis),
              {}, *strategy_group);
        }
        break;
      }
      case HloOpcode::kRngGetAndUpdateState: {
        strategy_group = CreateLeafStrategyGroupWithoutInNodes(instruction_id,
                                                               strategy_groups);
        AddReplicatedStrategy(ins, ins->shape(), cluster_env, strategy_map, 0,
                              {}, *strategy_group);
        break;
      }
      case HloOpcode::kIota: {
        strategy_group =
            CreateAllStrategiesGroup(
                ins, ins->shape(), instruction_id, strategy_groups, cluster_env,
                strategy_map, option, replicated_penalty, call_graph,
                only_allow_divisible,
                /* create_replicated_strategies */ true,
                /* create_partially_replicated_strategies */ true)
                .value();
        break;
      }
      case HloOpcode::kTuple: {
        strategy_group = CreateTupleStrategyGroup(instruction_id);
        for (size_t i = 0; i < ins->operand_count(); ++i) {
          const HloInstruction* operand = ins->operand(i);
          const StrategyGroup& src_strategy_group = *strategy_map.at(operand);
          auto child_strategies = MaybeFollowInsStrategyGroup(
              src_strategy_group, operand->shape(), instruction_id,
              strategy_groups, cluster_env, pretrimmed_strategy_map);
          child_strategies->tuple_element_idx = i;
          strategy_group->AddChild(std::move(child_strategies));
        }

        if (ins->users().size() == 1 &&
            ins->users()[0]->opcode() == HloOpcode::kWhile) {
          const HloInstruction* while_op = ins->users()[0];
          while_body_args_to_input_tuple[while_op->while_body()
                                             ->parameter_instruction(0)] = ins;
          while_body_args_to_input_tuple[while_op->while_condition()
                                             ->parameter_instruction(0)] = ins;
        }

        break;
      }
      case HloOpcode::kGetTupleElement: {
        const HloInstruction* operand = ins->operand(0);
        const StrategyGroup& src_strategy_group = *strategy_map.at(operand);
        CHECK(src_strategy_group.is_tuple);
        const auto& src_children = src_strategy_group.GetChildren();
        strategy_group = MaybeFollowInsStrategyGroup(
            *src_children[ins->tuple_index()], ins->shape(), instruction_id,
            strategy_groups, cluster_env, pretrimmed_strategy_map);
        break;
      }
      case HloOpcode::kCustomCall: {
        auto generate_non_following_strategies =
            [&](bool only_replicated,
                absl::flat_hash_set<int64_t>
                    operands_to_consider_all_strategies_for = {}) {
              if (only_replicated) {
                if (ins->shape().IsTuple()) {
                  strategy_group = CreateTupleStrategyGroup(instruction_id);
                  for (size_t i = 0; i < ins->shape().tuple_shapes().size();
                       ++i) {
                    std::unique_ptr<StrategyGroup> child_strategies =
                        CreateLeafStrategyGroup(instruction_id, ins,
                                                strategy_map, strategy_groups);
                    AddReplicatedStrategy(ins, ins->shape().tuple_shapes(i),
                                          cluster_env, strategy_map,
                                          replicated_penalty, {},
                                          *child_strategies);
                    strategy_group->AddChild(std::move(child_strategies));
                  }
                } else {
                  strategy_group = CreateLeafStrategyGroup(
                      instruction_id, ins, strategy_map, strategy_groups);
                  AddReplicatedStrategy(ins, ins->shape(), cluster_env,
                                        strategy_map, replicated_penalty, {},
                                        *strategy_group);
                }
                return;
              }
              strategy_group =
                  CreateAllStrategiesGroup(
                      ins, ins->shape(), instruction_id, strategy_groups,
                      cluster_env, strategy_map, option, replicated_penalty,
                      call_graph, only_allow_divisible,
                      /* create_replicated_strategies */ true,
                      /* create_partially_replicated_strategies */ true)
                      .value();
            };

        if (IsSPMDFullToShardShapeCustomCall(ins)) {
          return absl::InternalError(
              "An SPMDFullToShardShape call found outside a manually "
              "partitioned sub-graph.");
        } else if (IsSPMDShardToFullShapeCustomCall(ins)) {
          if (!ins->has_sharding()) {
            return absl::InternalError(
                "An SPMDShardToFullShape custom call found without a sharding "
                "annotation.");
          }
          generate_non_following_strategies(false);
        } else if (IsShardingCustomCall(ins)) {
          generate_non_following_strategies(false);
        } else if (IsTopKCustomCall(ins)) {
          generate_non_following_strategies(false, {0});
        } else if (IsPartialReduceCustomCall(ins)) {
          strategy_group =
              HandlePartialReduce(ins, instruction_id, strategy_groups,
                                  cluster_env, strategy_map, call_graph);
        } else if (OutputInputSameShapes(ins)) {
          auto* partitioner =
              GetCustomCallPartitioner(ins->custom_call_target());
          if (partitioner && partitioner->IsCustomCallShardable(ins)) {
            // Follows operand 0's strategies if this custom-call op is
            // shardable and has the same input and output sizes.
            const HloInstruction* operand = ins->operand(0);
            const StrategyGroup& src_strategy_group = *strategy_map.at(operand);
            strategy_group = MaybeFollowInsStrategyGroup(
                src_strategy_group, ins->shape(), instruction_id,
                strategy_groups, cluster_env, pretrimmed_strategy_map);
          }
        } else if (ins->has_sharding()) {
          generate_non_following_strategies(false);
        } else {
          // TODO (b/258723035) Handle CustomCall ops for GPUs in a better way.
          generate_non_following_strategies(true);
        }
        break;
      }
      case HloOpcode::kWhile: {
        strategy_group = CreateTupleStrategyGroup(instruction_id);
        const auto& src_strategy_group = *strategy_map.at(ins->operand(0));
        const auto& src_children = src_strategy_group.GetChildren();
        for (size_t i = 0; i < ins->shape().tuple_shapes().size(); ++i) {
          auto child_strategies = MaybeFollowInsStrategyGroup(
              *src_children[i], ins->shape().tuple_shapes().at(i),
              instruction_id, strategy_groups, cluster_env,
              pretrimmed_strategy_map);
          child_strategies->tuple_element_idx = i;
          strategy_group->AddChild(std::move(child_strategies));
        }

        break;
      }
      case HloOpcode::kConditional:
      case HloOpcode::kInfeed:
      case HloOpcode::kSort: {
        strategy_group =
            CreateAllStrategiesGroup(
                ins, ins->shape(), instruction_id, strategy_groups, cluster_env,
                strategy_map, option, replicated_penalty, call_graph,
                only_allow_divisible,
                /* create_replicated_strategies */ true,
                /* create_partially_replicated_strategies */ true)
                .value();
        break;
      }
      case HloOpcode::kOutfeed: {
        strategy_group = CreateLeafStrategyGroup(instruction_id, ins,
                                                 strategy_map, strategy_groups);
        GenerateOutfeedStrategy(ins, ins->shape(), cluster_env, strategy_map,
                                replicated_penalty, *strategy_group);
        break;
      }
      case HloOpcode::kRecv:
      case HloOpcode::kRecvDone:
      case HloOpcode::kSend: {
        strategy_group = CreateTupleStrategyGroup(instruction_id);
        for (size_t i = 0; i < ins->shape().tuple_shapes().size(); ++i) {
          std::unique_ptr<StrategyGroup> child_strategies =
              CreateLeafStrategyGroup(instruction_id, ins, strategy_map,
                                      strategy_groups);
          AddReplicatedStrategy(ins, ins->shape().tuple_shapes(i), cluster_env,
                                strategy_map, 0, {}, *child_strategies);
          child_strategies->tuple_element_idx = i;
          strategy_group->AddChild(std::move(child_strategies));
        }
        break;
      }
      case HloOpcode::kSendDone: {
        strategy_group = CreateLeafStrategyGroup(instruction_id, ins,
                                                 strategy_map, strategy_groups);
        AddReplicatedStrategy(ins, ins->shape(), cluster_env, strategy_map, 0,
                              {}, *strategy_group);
        break;
      }
      case HloOpcode::kAfterAll: {
        strategy_group = CreateLeafStrategyGroup(instruction_id, ins,
                                                 strategy_map, strategy_groups);
        AddReplicatedStrategy(ins, ins->shape(), cluster_env, strategy_map,
                              replicated_penalty, {}, *strategy_group);
        break;
      }
      default:
        LOG(FATAL) << "Unhandled instruction: " + ins->ToString();
    }
    CHECK(strategy_group != nullptr);
    RemoveDuplicatedStrategy(*strategy_group);
    shardy_unrepresentable_strategies +=
        CanonicalizeOrRemoveShardyStrategies(*strategy_group,
                                             cluster_env.device_mesh_);
    if (ins->has_sharding() && ins->opcode() != HloOpcode::kOutfeed) {
      // Finds the sharding strategy that aligns with the given sharding spec
      // Do not merge nodes if this one instruction has annotations.
      TrimOrGenerateStrategiesBasedOnExistingSharding(
          ins->shape(), strategy_map, instructions, ins->sharding(),
          cluster_env, pretrimmed_strategy_map, call_graph,
          option.nd_sharding_iteratively_strict_search_space, *strategy_group);
    }
    if (!option.allow_shardings_small_dims_across_many_devices) {
      RemoveShardingsWhereSmallDimsShardedAcrossManyDevices(
          ins->shape(), /* instruction_has_user_sharding */ ins->has_sharding(),
          *strategy_group);
    }
    if (!strategy_group->is_tuple && strategy_group->following) {
      if (!LeafVectorsAreConsistent(
              strategy_group->GetStrategies(),
              strategy_group->following->GetStrategies())) {
        // It confuses the solver if two instructions have different number of
        // sharding strategies but share the same ILP variable. The solver would
        // run much longer and/or return infeasible solutions. So if two
        // strategies are inconsistent, we unfollow them.
        CHECK(!is_follow_necessary_for_correctness)
            << "Reverting a following decision that is necessary for "
               "correctness. Please report this as a bug.";
        strategy_group->following = nullptr;
      }
    } else if (strategy_group->is_tuple) {
      for (size_t i = 0; i < strategy_group->GetChildren().size(); i++) {
        auto& child = strategy_group->GetChildren().at(i);
        if (child->following &&
            !LeafVectorsAreConsistent(child->GetStrategies(),
                                      child->following->GetStrategies())) {
          CHECK(!is_follow_necessary_for_correctness)
              << "Reverting a following decision that is necessary for "
                 "correctness. Please report this as a bug.";
          child->following = nullptr;
        }
      }
    }

    // A propagated layout must be a real candidate, not merely a
    // departure-cost hint. Enumeration can omit physically distinct tile
    // assignments for ordinary operators too (notably concatenates sharded on
    // a non-leading dimension).  Include such layouts with their actual
    // operand resharding and materialization costs so the reference plan is a
    // feasible point in the same optimization problem.
    if (option.use_sharding_propagation_for_default_shardings) {
      auto propagated = sharding_propagation_solution.find(ins);
      if (propagated != sharding_propagation_solution.end()) {
        ++propagated_sources_found;
        std::function<void(StrategyGroup&, const Shape&, const HloSharding&)>
            seed_propagated_strategy;
        seed_propagated_strategy =
            [&](StrategyGroup& group, const Shape& shape,
                const HloSharding& sharding) {
              if (group.is_tuple) {
                if (!sharding.IsTuple() ||
                    group.GetChildren().size() != shape.tuple_shapes().size()) {
                  return;
                }
                for (size_t i = 0; i < group.GetChildren().size(); ++i) {
                  seed_propagated_strategy(*group.GetChildren()[i],
                                           shape.tuple_shapes(i),
                                           sharding.tuple_elements().at(i));
                }
                return;
              }
              // This sharding was produced for this exact instruction shape
              // by XLA's propagation pass.  Do not revalidate it with the
              // generic shape-only overload: that overload rejects valid
              // physically transposed partial-replication assignments when
              // it lacks the module's device context.
              if (!shape.IsArray()) {
                ++propagated_nonarray_leaves;
                return;
              }
              std::optional<HloSharding> canonical = CanonicalizeForShardy(
                  sharding, cluster_env.device_mesh_);
              if (!canonical.has_value()) {
                ++shardy_unrepresentable_strategies;
                return;
              }
              const HloSharding& solver_sharding = *canonical;
              const bool is_heavy =
                  ins->opcode() == HloOpcode::kDot ||
                  ins->opcode() == HloOpcode::kConvolution;
              std::optional<HloSharding> propagated_reduce_input;
              if (ins->opcode() == HloOpcode::kReduce &&
                  ins->operand_count() > 0) {
                auto input_it =
                    sharding_propagation_solution.find(ins->operand(0));
                if (input_it != sharding_propagation_solution.end()) {
                  propagated_reduce_input = CanonicalizeForShardy(
                      input_it->second, cluster_env.device_mesh_);
                }
              }
              const auto& existing_inputs = group.GetStrategyInputShardings();
              for (size_t strategy_index = 0;
                   strategy_index < group.GetStrategies().size();
                   ++strategy_index) {
                const ShardingStrategy& strategy =
                    group.GetStrategies()[strategy_index];
                // Shard groups and reduction annotations constrain
                // propagation but do not change the physical partitioning
                // selected by the solver.  Treat an identical serialized
                // device/tile assignment as the same candidate.
                if (PhysicallyEquivalentShardings(strategy.output_sharding,
                                                   solver_sharding)) {
                  // Reduce strategies are contracts over both the data input
                  // and result.  The historical output-only check discarded
                  // propagated reduce-scatter layouts whenever an enumerated
                  // strategy had the same result but a different input.
                  if (propagated_reduce_input.has_value() &&
                      strategy_index < existing_inputs.size() &&
                      !existing_inputs[strategy_index].shardings.empty() &&
                      existing_inputs[strategy_index].shardings[0].has_value() &&
                      !PhysicallyEquivalentShardings(
                          *existing_inputs[strategy_index].shardings[0],
                          *propagated_reduce_input)) {
                    continue;
                  }
                  ++propagated_leaves_already_present;
                  return;
                }
              }
              if (is_heavy) {
                // Propagated operand shardings are instruction-boundary
                // layouts, not a new local dot/convolution kernel strategy.
                // Only enumerated heavy-op candidates carry GSPMD's actual
                // input requirements, collectives, and backend temporaries.
                ++propagated_nonarray_leaves;
                return;
              }
              if (ins->opcode() == HloOpcode::kReduce &&
                  propagated_reduce_input.has_value()) {
                if (group.following != nullptr) {
                  if (is_follow_necessary_for_correctness) {
                    ++propagated_leaves_following;
                    return;
                  }
                  group.following = nullptr;
                }

                InputShardings input_shardings = {absl::StrCat(
                    "propagated-reduce-exact ",
                    ToStringSimple(solver_sharding))};
                ReshardingCosts communication_resharding_costs;
                ReshardingCosts memory_resharding_costs;
                for (int64_t operand_index = 0;
                     operand_index < ins->operand_count(); ++operand_index) {
                  const HloInstruction* operand = ins->operand(operand_index);
                  const StrategyGroup& operand_group =
                      *strategy_map.at(operand);
                  if (operand_index == 0) {
                    input_shardings.shardings.push_back(
                        *propagated_reduce_input);
                    communication_resharding_costs.push_back(
                        CommunicationReshardingCostVector(
                            operand_group, operand->shape(),
                            *propagated_reduce_input, cluster_env));
                    memory_resharding_costs.push_back(
                        MemoryReshardingCostVector(
                            operand_group, operand->shape(),
                            *propagated_reduce_input, cluster_env));
                  } else {
                    input_shardings.shardings.push_back(std::nullopt);
                    const std::vector<double> zeros(
                        operand_group.GetStrategies().size(), 0.0);
                    communication_resharding_costs.push_back(zeros);
                    memory_resharding_costs.push_back(zeros);
                  }
                }

                const auto& input_dim_to_mesh =
                    cluster_env.GetTensorDimToMeshDimWrapper(
                        ins->operand(0)->shape(), *propagated_reduce_input,
                        /*consider_reverse_device_meshes=*/true,
                        /*crash_at_error=*/false);
                const auto& output_dim_to_mesh =
                    cluster_env.GetTensorDimToMeshDimWrapper(
                        shape, solver_sharding,
                        /*consider_reverse_device_meshes=*/true,
                        /*crash_at_error=*/false);
                absl::flat_hash_set<int64_t> output_mesh_axes;
                for (int64_t mesh_axis : output_dim_to_mesh) {
                  if (mesh_axis >= 0) output_mesh_axes.insert(mesh_axis);
                }
                std::vector<int64_t> reduced_mesh_axes;
                for (int64_t reduced_dimension : ins->dimensions()) {
                  if (reduced_dimension >= 0 &&
                      reduced_dimension < input_dim_to_mesh.size() &&
                      input_dim_to_mesh[reduced_dimension] >= 0) {
                    reduced_mesh_axes.push_back(
                        input_dim_to_mesh[reduced_dimension]);
                  }
                }
                double communication_cost = 0.0;
                const double local_output_bytes =
                    ByteSizeOfShapeWithSharding(shape, solver_sharding);
                double reduce_scatter_input_bytes = local_output_bytes;
                for (int64_t mesh_axis : reduced_mesh_axes) {
                  if (output_mesh_axes.contains(mesh_axis)) {
                    reduce_scatter_input_bytes *=
                        cluster_env.device_mesh_.dim(mesh_axis);
                  }
                }
                for (int64_t mesh_axis : reduced_mesh_axes) {
                  if (output_mesh_axes.contains(mesh_axis)) {
                    communication_cost += cluster_env.ReduceScatterCost(
                        reduce_scatter_input_bytes, mesh_axis);
                    reduce_scatter_input_bytes /=
                        cluster_env.device_mesh_.dim(mesh_axis);
                  } else {
                    communication_cost += cluster_env.AllReduceCost(
                        local_output_bytes, mesh_axis);
                  }
                }
                group.AddStrategy(
                    ShardingStrategy(
                        {solver_sharding,
                         /*compute_cost=*/0.0, communication_cost,
                         local_output_bytes,
                         std::move(communication_resharding_costs),
                         std::move(memory_resharding_costs)}),
                    std::move(input_shardings));
                ++propagated_leaves_added;
                return;
              }
              // A follower can still have a different physical output
              // sharding from its leader (for example split/pad nodes in the
              // recurrent Gemma graph).  Following is only a search-space
              // reduction for these nodes.  If it would make the propagated
              // incumbent unrepresentable, detach the non-mandatory follower
              // and add the exact propagated layout below.
              if (group.following != nullptr) {
                if (is_follow_necessary_for_correctness) {
                  ++propagated_leaves_following;
                  return;
                }
                group.following = nullptr;
              }
              InputShardings input_shardings = {
                  absl::StrCat("propagated ",
                               ToStringSimple(solver_sharding))};
              ReshardingCosts communication_resharding_costs;
              ReshardingCosts memory_resharding_costs;
              if (ins->operand_count() > 0) {
                // Tuple/control-flow operands need opcode-specific handling;
                // their leaf groups are already represented by following
                // strategies.  Do not invent an incomplete candidate.
                if (ins->opcode() == HloOpcode::kConditional ||
                    ins->operand(0)->shape().IsTuple()) {
                  ++propagated_nonarray_leaves;
                  return;
                }
                std::tie(communication_resharding_costs,
                         memory_resharding_costs) =
                    GenerateReshardingCostsAndMissingShardingsForAllOperands(
                        ins, solver_sharding, strategy_map, cluster_env,
                        call_graph, input_shardings);
              }
              double compute_cost = 0.0;
              if ((ins->opcode() == HloOpcode::kDot ||
                   ins->opcode() == HloOpcode::kConvolution) &&
                  input_shardings.shardings.size() >= 2 &&
                  input_shardings.shardings[0].has_value() &&
                  input_shardings.shardings[1].has_value()) {
                const std::array<HloSharding, 2> concrete_inputs = {
                    *input_shardings.shardings[0],
                    *input_shardings.shardings[1]};
                compute_cost = EstimateDotOrConvComputeCost(
                    ins, hlo_cost_analysis, solver_sharding, concrete_inputs);
              }
              group.AddStrategy(
                  ShardingStrategy(
                      {solver_sharding, compute_cost,
                       /*communication_cost=*/0,
                       static_cast<double>(
                           ByteSizeOfShapeWithSharding(shape,
                                                       solver_sharding)),
                       std::move(communication_resharding_costs),
                       std::move(memory_resharding_costs)}),
                  std::move(input_shardings));
              ++propagated_leaves_added;
            };
        seed_propagated_strategy(*strategy_group, ins->shape(),
                                 propagated->second);
      }
    }

    // Dot and convolution handlers already use shape-calibrated rooflines.
    // Charge every other materialized kernel root here so the objective covers
    // optimizer updates, reductions, gathers/scatters, and elementwise work.
    // This happens before execution-count scaling, so statically counted loop
    // bodies contribute their complete runtime rather than a one-iteration
    // proxy.
    AddGenericKernelCosts(*ins, *strategy_group);
    if (instruction_execution_counts.contains(ins)) {
      ScaleCostsWithExecutionCounts(instruction_execution_counts.at(ins),
                                    *strategy_group);
    } else {
      VLOG(5) << "No execution count available for " << ins->name();
    }
    XLA_VLOG_LINES(2,
                   absl::StrCat("strategies:\n", strategy_group->ToString()));

    // Debug options: forcibly set the strategy of some instructions.
    if (option.force_strategy) {
      std::vector<int64_t> inst_indices = option.force_strategy_inst_indices;
      std::vector<std::string> stra_names = option.force_strategy_stra_names;
      CHECK_EQ(inst_indices.size(), stra_names.size());
      auto it = absl::c_find(inst_indices, strategy_group->node_idx);
      if (it != inst_indices.end()) {
        CHECK(!strategy_group->is_tuple);
        std::vector<std::pair<ShardingStrategy, InputShardings>> new_strategies;
        int64_t idx = it - inst_indices.begin();
        const auto& strategy_input_shardings =
            strategy_group->GetStrategyInputShardings();
        for (size_t iid = 0; iid < strategy_input_shardings.size(); ++iid) {
          const InputShardings& input_shardings = strategy_input_shardings[iid];
          const ShardingStrategy& strategy =
              strategy_group->GetStrategyForInputShardings(iid);
          if (input_shardings.name == stra_names[idx]) {
            new_strategies.push_back({strategy, input_shardings});
          }
        }
        strategy_group->ClearStrategies();
        for (const auto& [strategy, input_shardings] : new_strategies) {
          strategy_group->AddStrategy(strategy, input_shardings);
        }
      }
    }

    // When trying out multiple mesh shapes in the presence of user specified
    // sharding (as in
    // AutoShardingTest.AutoShardingKeepUserShardingInputOutput), there may be a
    // situation when we cannot generate any shardings for an instruction when
    // the mesh shape we're trying does not match with the mesh shape used in
    // user specified shardings. So we disable the check in that situation.
    if (!trying_multiple_mesh_shapes) {
      CHECK(strategy_group->is_tuple ||
            !strategy_group->GetStrategies().empty())
          << ins->ToString() << " does not have any valid strategies.";
    } else if (!(strategy_group->is_tuple ||
                 !strategy_group->GetStrategies().empty())) {
      return absl::Status(
          absl::StatusCode::kFailedPrecondition,
          "Could not generate any shardings for an instruction due "
          "to mismatched mesh shapes.");
    }
    // Checks the shape of resharding_costs is valid. It will check fail if the
    // shape is not as expected.
    // CheckReshardingCostsShape(strategies.get());
    CheckMemoryCosts(*strategy_group, ins->shape());
    strategy_map[ins] = std::move(strategy_group);
  }  // end of for loop

  LOG(INFO) << "Propagated source candidates: found="
            << propagated_sources_found << " added="
            << propagated_leaves_added << " already_present="
            << propagated_leaves_already_present << " following="
            << propagated_leaves_following << " nonarray="
            << propagated_nonarray_leaves;
  LOG(INFO) << "Removed Shardy-unrepresentable strategies: "
            << shardy_unrepresentable_strategies;

  return std::make_tuple(std::move(strategy_map), std::move(strategy_groups),
                         std::move(associative_dot_pairs));
}

// NOLINTEND

}  // namespace spmd
}  // namespace xla

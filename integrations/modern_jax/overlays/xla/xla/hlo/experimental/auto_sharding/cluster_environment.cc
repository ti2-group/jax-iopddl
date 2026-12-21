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

#include "xla/hlo/experimental/auto_sharding/cluster_environment.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/types/span.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_device_mesh.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_strategy.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_util.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/service/spmd/spmd_partitioner_util.h"
#include "xla/shape.h"

namespace xla {
namespace spmd {

namespace {
std::optional<double> AxisEnvironmentValue(const char* name, int axis) {
  const char* cursor = std::getenv(name);
  if (cursor == nullptr || *cursor == '\0') return std::nullopt;
  for (int current = 0;; ++current) {
    char* end = nullptr;
    const double value = std::strtod(cursor, &end);
    if (end == cursor || !std::isfinite(value) || value < 0) return std::nullopt;
    if (current == axis) return value;
    if (*end != ':' && *end != ',') return std::nullopt;
    cursor = end + 1;
  }
}

std::optional<double> CalibratedCollectiveCost(
    const char* alpha_name, const char* beta_name, int axis,
    bool flattened_mesh, double byte_factor, double bytes) {
  const char* mode = std::getenv("XLA_AUTO_SHARDING_COST_MODEL");
  if (mode == nullptr || std::string(mode) != "calibrated") return std::nullopt;
  std::optional<double> alpha;
  std::optional<double> beta;
  if (flattened_mesh) {
    std::string flat_alpha_name(alpha_name);
    std::string flat_beta_name(beta_name);
    constexpr size_t kPrefixLength = 18;  // strlen("XLA_AUTO_SHARDING_")
    flat_alpha_name.insert(kPrefixLength, "FLAT_");
    flat_beta_name.insert(kPrefixLength, "FLAT_");
    alpha = AxisEnvironmentValue(flat_alpha_name.c_str(), /*axis=*/0);
    beta = AxisEnvironmentValue(flat_beta_name.c_str(), /*axis=*/0);
  }
  if (!alpha || !beta) {
    alpha = AxisEnvironmentValue(alpha_name, axis);
    beta = AxisEnvironmentValue(beta_name, axis);
  }
  if (!alpha || !beta) return std::nullopt;
  return std::round(*alpha + *beta * byte_factor * bytes);
}

double NonnegativeEnvironmentDouble(const char* name, double fallback) {
  const char* text = std::getenv(name);
  if (text == nullptr || *text == '\0') return fallback;
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(value) || value < 0) {
    LOG(ERROR) << "Ignoring invalid " << name << "=" << text;
    return fallback;
  }
  return value;
}

}  // namespace

double ClusterEnvironment::AllGatherCost(double num_bytes, int mesh_dim) const {
  if (auto_sharding_option_.force_override_all_gather_cost) {
    return auto_sharding_option_.all_gather_cost;
  }

  if (prof_result_.Enabled()) {
    return prof_result_.EstimateAllGatherCost(cached_replica_groups_[mesh_dim],
                                              num_bytes / 4, "float32");
  }

  int64_t num_devices = device_mesh_.dim(mesh_dim);
  if (auto calibrated = CalibratedCollectiveCost(
          "XLA_AUTO_SHARDING_ALL_GATHER_ALPHA",
          "XLA_AUTO_SHARDING_ALL_GATHER_BETA", mesh_dim,
          device_mesh_.num_dimensions() == 1,
          static_cast<double>(num_devices - 1) / num_devices, num_bytes)) {
    return *calibrated;
  }
  return (round(mesh_alpha_[mesh_dim] + mesh_beta_[mesh_dim] *
                                            (num_devices - 1) / num_devices *
                                            num_bytes) +
          0.1);
}

double ClusterEnvironment::FlatMeshAllGatherCost(double num_bytes) const {
  if (auto_sharding_option_.force_override_all_gather_cost) {
    return auto_sharding_option_.all_gather_cost;
  }
  if (total_devices_ <= 1) return 0.0;
  if (auto calibrated = CalibratedCollectiveCost(
          "XLA_AUTO_SHARDING_ALL_GATHER_ALPHA",
          "XLA_AUTO_SHARDING_ALL_GATHER_BETA", /*axis=*/0,
          /*flattened_mesh=*/true,
          static_cast<double>(total_devices_ - 1) / total_devices_,
          num_bytes)) {
    return *calibrated;
  }

  // Older profiles have no flattened-mesh row.  A flattened collective is at
  // least as expensive as its slowest logical-axis stage.  This fallback is
  // deliberately topology-based and contains no workload-specific factor.
  double cost = 0.0;
  for (int mesh_dim : non_zero_mesh_dims_) {
    cost = std::max(cost, AllGatherCost(num_bytes, mesh_dim));
  }
  return cost;
}

double ClusterEnvironment::FlatMeshAllToAllCost(double num_bytes) const {
  if (auto_sharding_option_.force_override_all_to_all_cost) {
    return auto_sharding_option_.all_to_all_cost;
  }
  if (total_devices_ <= 1) return 0.0;
  if (auto calibrated = CalibratedCollectiveCost(
          "XLA_AUTO_SHARDING_ALL_TO_ALL_ALPHA",
          "XLA_AUTO_SHARDING_ALL_TO_ALL_BETA", /*axis=*/0,
          /*flattened_mesh=*/true,
          static_cast<double>(total_devices_ - 1) /
              (total_devices_ * total_devices_),
          num_bytes)) {
    return *calibrated;
  }
  double cost = 0.0;
  for (int mesh_dim : non_zero_mesh_dims_) {
    cost = std::max(cost, AllToAllCost(num_bytes, mesh_dim));
  }
  return cost;
}

double ClusterEnvironment::FlatMeshCollectivePermuteCost(
    double num_bytes) const {
  if (total_devices_ <= 1) return 0.0;
  if (auto calibrated = CalibratedCollectiveCost(
          "XLA_AUTO_SHARDING_COLLECTIVE_PERMUTE_ALPHA",
          "XLA_AUTO_SHARDING_COLLECTIVE_PERMUTE_BETA", /*axis=*/0,
          /*flattened_mesh=*/true, /*byte_factor=*/1.0, num_bytes)) {
    return *calibrated;
  }
  // A missing flattened profile falls back to the slowest measured logical
  // axis, matching the critical-path convention used by calibration.
  double cost = 0.0;
  for (int mesh_dim : non_zero_mesh_dims_) {
    if (auto calibrated = CalibratedCollectiveCost(
            "XLA_AUTO_SHARDING_COLLECTIVE_PERMUTE_ALPHA",
            "XLA_AUTO_SHARDING_COLLECTIVE_PERMUTE_BETA", mesh_dim,
            /*flattened_mesh=*/false, /*byte_factor=*/1.0, num_bytes)) {
      cost = std::max(cost, *calibrated);
    }
  }
  return cost;
}

// TODO(zhuohan): distinguish dtype and reduce_op.
double ClusterEnvironment::AllReduceCost(double num_bytes, int32_t mesh_dim,
                                         int32_t mesh_dim_another) const {
  if (auto_sharding_option_.force_override_all_reduce_cost) {
    return auto_sharding_option_.all_reduce_cost;
  }

  if (prof_result_.Enabled()) {
    return prof_result_.EstimateAllReduceCost(cached_replica_groups_[mesh_dim],
                                              num_bytes / 4, "float32");
  }
  double alpha, beta;
  int64_t num_devices;
  if (mesh_dim_another == -1) {
    // Only communicating on one mesh dimension.
    alpha = mesh_alpha_[mesh_dim];
    beta = mesh_beta_[mesh_dim];
    num_devices = device_mesh_.dim(mesh_dim);
    if (auto calibrated = CalibratedCollectiveCost(
            "XLA_AUTO_SHARDING_ALL_REDUCE_ALPHA",
            "XLA_AUTO_SHARDING_ALL_REDUCE_BETA", mesh_dim,
            device_mesh_.num_dimensions() == 1,
            2.0 * (num_devices - 1) / num_devices, num_bytes)) {
      return *calibrated;
    }
  } else {
    // Communicating through both mesh dimensions.
    alpha = std::max(mesh_alpha_[mesh_dim], mesh_alpha_[mesh_dim_another]);
    beta = std::max(mesh_beta_[mesh_dim], mesh_beta_[mesh_dim_another]);
    num_devices = device_mesh_.num_elements();
  }
  return (
      round(alpha + beta * 2 * (num_devices - 1) / num_devices * num_bytes) +
      0.01);
}

double ClusterEnvironment::ReduceScatterCost(double num_bytes,
                                             int mesh_dim) const {
  if (auto_sharding_option_.force_override_reduce_scatter_cost) {
    return auto_sharding_option_.reduce_scatter_cost;
  }

  if (prof_result_.Enabled()) {
    return prof_result_.EstimateReduceScatterCost(
        cached_replica_groups_[mesh_dim], num_bytes / 4, "float32");
  }

  int64_t num_devices = device_mesh_.dim(mesh_dim);
  if (auto calibrated = CalibratedCollectiveCost(
          "XLA_AUTO_SHARDING_REDUCE_SCATTER_ALPHA",
          "XLA_AUTO_SHARDING_REDUCE_SCATTER_BETA", mesh_dim,
          device_mesh_.num_dimensions() == 1,
          static_cast<double>(num_devices - 1) / num_devices, num_bytes)) {
    return *calibrated;
  }
  return (round(mesh_alpha_[mesh_dim] + mesh_beta_[mesh_dim] *
                                            (num_devices - 1) / num_devices *
                                            num_bytes) +
          0.001);
}

double ClusterEnvironment::AllToAllCostUtil(double num_bytes, int mesh_dim,
                                            int64_t num_devices) const {
  // A penalty factor to make the theoretical cost match the
  // empirical cost on v100 + nvlink.
  double penalty_factor = static_cast<double>(num_devices) / 2.0;
  return (round(mesh_alpha_[mesh_dim] +
                mesh_beta_[mesh_dim] * (num_devices - 1) / num_devices /
                    num_devices * num_bytes * penalty_factor) +
          0.001);
}

double ClusterEnvironment::AllToAllCost(double num_bytes, int mesh_dim) const {
  if (auto_sharding_option_.force_override_all_to_all_cost) {
    return auto_sharding_option_.all_to_all_cost;
  }

  if (prof_result_.Enabled()) {
    return prof_result_.EstimateAllToAllCost(cached_replica_groups_[mesh_dim],
                                             num_bytes / 4, "float32");
  }

  int64_t num_devices = device_mesh_.dim(mesh_dim);
  if (auto calibrated = CalibratedCollectiveCost(
          "XLA_AUTO_SHARDING_ALL_TO_ALL_ALPHA",
          "XLA_AUTO_SHARDING_ALL_TO_ALL_BETA", mesh_dim,
          device_mesh_.num_dimensions() == 1,
          static_cast<double>(num_devices - 1) /
              (num_devices * num_devices), num_bytes)) {
    return *calibrated;
  }
  return AllToAllCostUtil(num_bytes, mesh_dim, num_devices);
}

template <typename T>
bool IsSubset(absl::btree_set<T> superset, absl::btree_set<T> subset) {
  for (const T& element : subset) {
    if (!superset.contains(element)) {
      return false;
    }
  }
  return true;
}

// Do not consider device id changes yet.
double ClusterEnvironment::ReshardingCostMixedMeshShape(
    const Shape& shape, const HloSharding& src_sharding,
    const HloSharding& dst_sharding) const {
  absl::StatusOr<std::vector<absl::btree_set<int64_t>>>
      src_tensor_dim_to_mesh_axis = GetTensorDimToMeshDimMixedMeshSharding(
          shape.dimensions().size(), src_sharding, device_mesh_,
          /*consider_reverse_device_meshes=*/true);
  absl::StatusOr<std::vector<absl::btree_set<int64_t>>>
      dst_tensor_dim_to_mesh_axis = GetTensorDimToMeshDimMixedMeshSharding(
          shape.dimensions().size(), dst_sharding, device_mesh_,
          /*consider_reverse_device_meshes=*/true);
  if (!src_tensor_dim_to_mesh_axis.ok() || !dst_tensor_dim_to_mesh_axis.ok()) {
    return OverestimateReplicationCost(shape, src_sharding, device_mesh_);
  }

  // Keep the analytical edge model consistent with GSPMD's actual complex
  // resharding support.  GSPMD cannot currently merge mesh axes that shard
  // different source tensor dimensions into one destination tensor dimension
  // (or perform the inverse split) without first fully replicating the value.
  // ReshardingCostMixedMeshShape previously priced those transitions as a
  // sequence of all-to-alls, even though PartitionedHlo::ReshardNoCache takes
  // its involuntary-full-rematerialization path.  Detect the same many-to-one
  // ownership change and charge the full replication that the backend emits.
  auto has_merged_axis_owners = [](
                                    const std::vector<absl::btree_set<int64_t>>&
                                        from,
                                    const std::vector<absl::btree_set<int64_t>>&
                                        to) {
    for (size_t to_dim = 0; to_dim < to.size(); ++to_dim) {
      absl::btree_set<size_t> owners;
      for (int64_t mesh_axis : to[to_dim]) {
        for (size_t from_dim = 0; from_dim < from.size(); ++from_dim) {
          if (from[from_dim].contains(mesh_axis)) {
            owners.insert(from_dim);
            break;
          }
        }
      }
      if (owners.size() > 1 && from[to_dim] != to[to_dim]) return true;
    }
    return false;
  };
  if (has_merged_axis_owners(*src_tensor_dim_to_mesh_axis,
                             *dst_tensor_dim_to_mesh_axis) ||
      has_merged_axis_owners(*dst_tensor_dim_to_mesh_axis,
                             *src_tensor_dim_to_mesh_axis)) {
    return OverestimateReplicationCost(shape, src_sharding, device_mesh_);
  }

  std::vector<int64_t> collective_mesh_axes;
  // Only consider sharded dimensions, do not consider replicate_on_last_dim.
  for (size_t i = 0; i < shape.dimensions().size(); ++i) {
    if ((*src_tensor_dim_to_mesh_axis)[i] ==
        (*dst_tensor_dim_to_mesh_axis)[i]) {
      continue;
    }
    if (IsSubset((*dst_tensor_dim_to_mesh_axis)[i],
                 (*src_tensor_dim_to_mesh_axis)[i])) {
      // do nothing; the dst is sharded more than the src
      continue;
    }
    if (!IsSubset((*src_tensor_dim_to_mesh_axis)[i],
                  (*dst_tensor_dim_to_mesh_axis)[i])) {
      // Do not support this sharding, assuming it is gonna be very expensive.
      return OverestimateReplicationCost(shape, src_sharding, device_mesh_);
    }
    for (int64_t mesh_dim : (*src_tensor_dim_to_mesh_axis)[i]) {
      if (!(*dst_tensor_dim_to_mesh_axis)[i].contains(mesh_dim)) {
        collective_mesh_axes.push_back(mesh_dim);
      }
    }
  }

  auto is_mesh_axis_used_for_dst_sharding = [&](int64_t mesh_dim) {
    int end = dst_sharding.ReplicateOnLastTileDim()
                  ? dst_tensor_dim_to_mesh_axis->size() - 1
                  : dst_tensor_dim_to_mesh_axis->size();
    for (int i = 0; i < end; ++i) {
      if ((*dst_tensor_dim_to_mesh_axis)[i].contains(mesh_dim)) {
        return true;
      }
    }
    return false;
  };

  double resharding_cost = 0.0;
  double communication_bytes =
      ByteSizeOfShapeWithSharding(shape, src_sharding);
  for (int mesh_dim : collective_mesh_axes) {
    bool used_for_dst_sharding = is_mesh_axis_used_for_dst_sharding(mesh_dim);
    if (used_for_dst_sharding) {
      resharding_cost += AllToAllCost(communication_bytes, mesh_dim);
    } else {
      resharding_cost += AllGatherCost(communication_bytes, mesh_dim);
      communication_bytes *= device_mesh_.dim(mesh_dim);
    }
  }
  return resharding_cost;
}

double ClusterEnvironment::CollectivePermuteCost(
    double num_bytes,
    absl::Span<const std::pair<int64_t, int64_t>> src_dst_pairs) const {
  absl::flat_hash_map<int64_t, std::vector<int64_t>> device_to_index_map;
  device_mesh_.Each([&](absl::Span<const int64_t> indices, int64_t device) {
    std::vector<int64_t> indices_vector;
    for (auto i : indices) {
      indices_vector.push_back(i);
    }
    device_to_index_map[device] = indices_vector;
  });
  double max_cost = 0;
  for (const auto& pair : src_dst_pairs) {
    auto src_device_indices = device_to_index_map[pair.first];
    auto dst_device_indices = device_to_index_map[pair.second];
    CHECK_EQ(src_device_indices.size(), dst_device_indices.size());
    double pair_cost = 0;
    for (size_t i = 0; i < src_device_indices.size(); ++i) {
      pair_cost += (src_device_indices[i] == dst_device_indices[i])
                       ? 0.0
                       : (mesh_alpha_[i] + mesh_beta_[i] * num_bytes);
    }
    max_cost = std::max(pair_cost, max_cost);
  }
  return max_cost;
}

// Overestimate the cost of replicating a tensor by decomposing the resharding
// operation as an all-gather on all mesh dimensions.
double ClusterEnvironment::OverestimateReplicationCost(
    const Shape& shape, const HloSharding& src_sharding,
    const DeviceMesh& device_mesh) const {
  if (src_sharding.IsReplicated()) {
    return 0;
  }
  int64_t bytes_moved = ByteSizeOfShapeWithSharding(shape, src_sharding);
  double cost = 0.0;
  for (size_t i = 0; i < device_mesh.num_dimensions(); ++i) {
    cost += src_sharding.IsReplicatedOrSingleDevice()
                ? this->AllReduceCost(bytes_moved, i)
                : this->AllGatherCost(bytes_moved, i);
    bytes_moved *= device_mesh.dimensions()[i];
  }
  return cost;
}

double ClusterEnvironment::TryCollectivePermuteForResharding(
    const Shape& shape, const HloSharding& src_spec,
    const HloSharding& dst_spec) const {
  TileAssignment dst_spc_device_assignment = dst_spec.device_assignment();
  auto reshard_with_collective_permute = [&]() {
    std::vector<std::pair<int64_t, int64_t>> src_dst_pairs;
    src_spec.EachTile(
        [&](absl::Span<const int64_t> indices, int64_t src_device) {
          int64_t dst_device = dst_spc_device_assignment(indices);
          src_dst_pairs.emplace_back(src_device, dst_device);
        });
    return this->CollectivePermuteCost(
        ByteSizeOfShapeWithSharding(shape, src_spec), src_dst_pairs);
  };

  if (CanReshardWithCollectivePermute(src_spec, dst_spec)) {
    return reshard_with_collective_permute();
  }
  if (auto src_tgt_dims =
          GetReshardAllToAllSourceTargetDims(src_spec, dst_spec)) {
    if (src_tgt_dims->empty()) {
      // If the device order is different in the target, fix the order with
      // ReshardWithCollectivePermute.
      return reshard_with_collective_permute();
    }
    // Mirror PartitionedHlo::ReshardNoCache: this case is lowered directly by
    // ReshardWithAllToAll, one collective for every source/target dimension
    // pair. The historical cost model noticed the case but then fell through
    // to a logical mesh approximation, which is why some long solves gained
    // dozens of unpriced post-SPMD all-to-alls. Price the actual lowering
    // rather than applying a blanket surcharge to every transposed partial
    // layout.
    std::vector<int64_t> tile_counts(src_spec.dimensions().begin(),
                                     src_spec.dimensions().end());
    const double local_bytes = ByteSizeOfShapeWithSharding(shape, src_spec);
    double cost = 0.0;
    for (const auto& [source_dim, target_dim] : *src_tgt_dims) {
      if (source_dim < 0 || target_dim < 0 ||
          source_dim >= tile_counts.size() ||
          target_dim >= tile_counts.size() ||
          tile_counts[target_dim] <= 0 ||
          tile_counts[source_dim] % tile_counts[target_dim] != 0) {
        return OverestimateReplicationCost(shape, src_spec, device_mesh_);
      }
      const int64_t group_size =
          tile_counts[source_dim] / tile_counts[target_dim];
      if (group_size <= 1) continue;
      double collective_cost = 0.0;
      bool matched_axis = false;
      for (int axis = 0; axis < device_mesh_.num_dimensions(); ++axis) {
        if (device_mesh_.dim(axis) != group_size) continue;
        matched_axis = true;
        // AllToAllCost takes the per-participant input payload.  Its
        // calibrated byte factor already accounts for the collective group
        // size, so multiplying by group_size here double-counts the traffic.
        collective_cost =
            std::max(collective_cost, AllToAllCost(local_bytes, axis));
      }
      if (!matched_axis) {
        for (int axis = 0; axis < device_mesh_.num_dimensions(); ++axis) {
          if (device_mesh_.dim(axis) <= 1) continue;
          collective_cost =
              std::max(collective_cost, AllToAllCost(local_bytes, axis));
        }
      }
      cost += collective_cost;
      tile_counts[source_dim] /= group_size;
      tile_counts[target_dim] *= group_size;
    }
    return cost;
  }
  // We currently do not handle these cases. These cases previously returned an
  // infinite resharding cost. Instead, we now overestimate the actual
  // resharding cost by decomposing the resharding operation, say from sharding
  // s1 to sharding 2, into two steps:
  // 1. Replicate the tensor,
  // 2. Use dynamic-slice to extract the portion of the tensor as per sharding
  // s2.
  // Since we only estimate communication costs here, we only need to consider
  // the cost of step 1, ie. replicating the tensor starting from sharding
  // s2. We estimate this cost by invoking OverestimateReplicationCost.
  //
  // GSPMD implements this unsupported mapping by materializing a full tensor
  // on every device before repartitioning it.  The collective estimate alone
  // misses both allocation/bandwidth pressure and the extra launch sequence,
  // so expose the materialized bytes as an independent runtime-cost ablation.
  const double fallback_scale = NonnegativeEnvironmentDouble(
      "XLA_AUTO_SHARDING_FULL_REPLICATION_COST_SCALE", 1.0);
  const double materialization_ns_per_byte = NonnegativeEnvironmentDouble(
      "XLA_AUTO_SHARDING_FALLBACK_MATERIALIZATION_COST_NS_PER_BYTE", 0.0);
  const double full_bytes = ByteSizeOfShape(shape);
  const double local_bytes = ByteSizeOfShapeWithSharding(shape, src_spec);
  const double materialized_bytes = std::max(0.0, full_bytes - local_bytes);
  return fallback_scale *
             OverestimateReplicationCost(shape, src_spec, device_mesh_) +
         materialization_ns_per_byte * materialized_bytes;
}

double ClusterEnvironment::ReshardingCost(const Shape& shape,
                                          const HloSharding& src_spec,
                                          const HloSharding& dst_spec) const {
  // TODO(zhuohan): This function can be wrong and needs more tests.
  if (src_spec == dst_spec || IsUndefined(src_spec) ||
      src_spec.IsReplicated()) {
    return 0.0;
  }

  if (src_spec.num_devices() > device_mesh_.num_elements() ||
      dst_spec.num_devices() > device_mesh_.num_elements()) {
    LOG(WARNING)
        << "Full device sharding found when solving for the partial mesh "
        << spmd::ToString(device_mesh_.dimensions())
        << ". Overestimating the resharding cost by assuming full replication "
           "on the full device mesh "
        << spmd::ToString(device_mesh_.dimensions()) << ".";
    return OverestimateReplicationCost(shape, src_spec, original_device_mesh_);
  }

  // Direct all-to-all reshards are handled by
  // TryCollectivePermuteForResharding above using the same predicate and
  // source/target dimension sequence as GSPMD. Keep the remaining logical
  // gather/slice cases free of a representation-based blanket surcharge.
  double gspmd_expansion_cost = 0.0;
  auto WithGspmdExpansion = [&](double cost) {
    return cost >= kInfinityCost ? cost : cost + gspmd_expansion_cost;
  };

  CHECK(!IsUndefined(dst_spec));
  int64_t src_n_dim = NumTileDimensions(src_spec);
  int64_t dst_n_dim = NumTileDimensions(dst_spec);
  // When src_spec and dst_spec are for arrays with different number of
  // dimensions, which could happen when an instruction follows the sharding
  // of an operand with a different shape, we need to use their
  // TiledDataRank().
  size_t src_rank =
      src_spec.IsTiled() ? src_spec.TiledDataRank() : shape.dimensions().size();
  size_t dst_rank =
      dst_spec.IsTiled() ? dst_spec.TiledDataRank() : shape.dimensions().size();

  auto get_tensor_dim_to_mesh_dim = [&](int64_t rank,
                                        const HloSharding& sharding) {
    if (VectorGreaterThanOneElementCount(sharding.dimensions()) == 1 &&
        VectorGreaterThanOneElementCount(device_mesh_.dimensions()) > 1) {
      // sharding is 1D and device_mesh is 2D or 3D
      return GetTensorDimToMeshDimNoCrash(
          rank, sharding, device_mesh_1d_,
          /* consider_reverse_device_meshes */ false);
    } else {
      return GetTensorDimToMeshDimNoCrash(
          rank, sharding, device_mesh_,
          /* consider_reverse_device_meshes */ false);
    }
  };

  auto src_tensor_dim_to_mesh_dim_or =
      get_tensor_dim_to_mesh_dim(src_rank, src_spec);
  auto dst_tensor_dim_to_mesh_dim_or =
      get_tensor_dim_to_mesh_dim(dst_rank, dst_spec);

  if (!src_tensor_dim_to_mesh_dim_or.ok() && dst_spec.IsReplicated()) {
    auto equivalent_src_spec =
        HloSharding::IotaTile(src_spec.dimensions(), src_spec.metadata());
    if (auto equivalent_src_tensor_dim_to_mesh_dim_or =
            get_tensor_dim_to_mesh_dim(src_rank, equivalent_src_spec);
        equivalent_src_tensor_dim_to_mesh_dim_or.ok()) {
      src_tensor_dim_to_mesh_dim_or = equivalent_src_tensor_dim_to_mesh_dim_or;
    }
  }

  // TODO(pratikf) Currently, we return kInfinityCost when the input mesh shape
  // and mesh shape in the sharding do not match. This can possibly be better
  // handled.
  if (!src_tensor_dim_to_mesh_dim_or.ok() ||
      !dst_tensor_dim_to_mesh_dim_or.ok()) {
    return WithGspmdExpansion(
        TryCollectivePermuteForResharding(shape, src_spec, dst_spec));
  }

  std::vector<int64_t> src_tensor_dim_to_mesh_dim =
      src_tensor_dim_to_mesh_dim_or.value();
  std::vector<int64_t> dst_tensor_dim_to_mesh_dim =
      dst_tensor_dim_to_mesh_dim_or.value();

  if (src_n_dim != dst_n_dim && src_n_dim != -1 && dst_n_dim != -1) {
    return WithGspmdExpansion(
        ReshardingCostMixedMeshShape(shape, src_spec, dst_spec));
  }

  AdjustTensorMeshDimMapping(src_tensor_dim_to_mesh_dim, src_n_dim);
  AdjustTensorMeshDimMapping(dst_tensor_dim_to_mesh_dim, dst_n_dim);

  // Analyze the dims that need to dynamic-sliced or all-gather.
  std::vector<int> slice_dims;
  std::vector<int> all_gather_dims;
  for (int64_t i = 0; i < std::min(src_rank, dst_rank); ++i) {
    int src_mesh_dim = src_tensor_dim_to_mesh_dim[i];
    int dst_mesh_dim = dst_tensor_dim_to_mesh_dim[i];
    if (src_mesh_dim == dst_mesh_dim) {
      continue;
    }
    if (src_mesh_dim == -1) {
      slice_dims.push_back(src_mesh_dim);
      continue;
    }
    if (dst_mesh_dim == -1) {
      all_gather_dims.push_back(src_mesh_dim);
      continue;
    }
    // Do not allow other re-sharding patterns. (e.g., collective-permute)
    return WithGspmdExpansion(
        TryCollectivePermuteForResharding(shape, src_spec, dst_spec));
  }

  // Case 1: no communication is required. Only needs dynamic-slice.
  if (all_gather_dims.empty()) {
    return gspmd_expansion_cost;
  }

  // Do not allow some strange re-sharding patterns.
  if (slice_dims.size() > 1 && all_gather_dims.size() > 1) {
    return WithGspmdExpansion(
        TryCollectivePermuteForResharding(shape, src_spec, dst_spec));
  }

  // Case 2: all-to-all
  if (slice_dims.size() == 1 && all_gather_dims.size() == 1) {
    if (device_mesh_.dim(0) > 1 && device_mesh_.dim(1) > 1) {
      return WithGspmdExpansion(
          TryCollectivePermuteForResharding(shape, src_spec, dst_spec));
    }
    // Match the payload convention used by collective calibration: the input
    // bytes held by each participant, not the global logical tensor size.
    double bytes = ByteSizeOfShapeWithSharding(shape, src_spec);
    return WithGspmdExpansion(AllToAllCost(bytes, all_gather_dims.front()));
  }

  // Case 3: all-gather
  double bytes = ByteSizeOfShapeWithSharding(shape, src_spec);
  double cost = 0.0;
  for (int dim : all_gather_dims) {
    if (dim >= device_mesh_.num_dimensions()) {
      return WithGspmdExpansion(
          TryCollectivePermuteForResharding(shape, src_spec, dst_spec));
    }
    // The calibration payload is the local input to this gather.  Grow the
    // local value only after pricing the current mesh axis; multiplying first
    // passes the gathered output size and counts the group size twice.
    cost += AllGatherCost(bytes, dim);
    bytes *= device_mesh_.dim(dim);
  }
  return WithGspmdExpansion(cost);
}
}  // namespace spmd
}  // namespace xla

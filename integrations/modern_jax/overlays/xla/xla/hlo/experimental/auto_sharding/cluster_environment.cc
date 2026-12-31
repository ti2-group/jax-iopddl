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
#include <numeric>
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
#include "xla/hlo/utils/hlo_sharding_util.h"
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
  } else {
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

std::vector<int64_t> ClusterEnvironment::ParticipantAxes(
    const TileAssignment& tiles, absl::Span<const int64_t> dims) const {
  absl::flat_hash_map<int64_t, std::vector<int64_t>> coordinates;
  device_mesh_.Each([&](absl::Span<const int64_t> index, int64_t id) {
    coordinates[id].assign(index.begin(), index.end());
  });
  absl::btree_set<int64_t> axes;
  bool unknown = false;
  tiles.Each([&](absl::Span<const int64_t> index, int64_t id) {
    std::vector<int64_t> base(index.begin(), index.end());
    for (int64_t dim : dims) base[dim] = 0;
    const int64_t first = tiles(base);
    if (!coordinates.contains(id) || !coordinates.contains(first)) {
      unknown = true;
      return;
    }
    for (int i = 0; i < device_mesh_.num_dimensions(); ++i) {
      if (coordinates.at(id)[i] != coordinates.at(first)[i]) axes.insert(i);
    }
  });
  if (unknown) return non_zero_mesh_dims_;
  return {axes.begin(), axes.end()};
}

std::vector<int64_t> ClusterEnvironment::TensorAxes(
    const HloSharding& sharding, absl::Span<const int64_t> dims) const {
  if (!sharding.IsTiled() || dims.empty()) return {};
  std::vector<int64_t> active;
  for (int64_t dim : dims) {
    if (dim >= 0 && dim < sharding.TiledDataRank() &&
        sharding.dimension(dim) > 1) {
      if (sharding.dimension(dim) == total_devices_) return non_zero_mesh_dims_;
      active.push_back(dim);
    }
  }
  if (active.empty()) return {};
  auto mapping = GetTensorDimToMeshDimMixedMeshSharding(
      sharding.TiledDataRank(), sharding, device_mesh_,
      /*consider_reverse_device_meshes=*/true);
  if (!mapping.ok()) return ParticipantAxes(sharding.tile_assignment(), active);
  absl::btree_set<int64_t> axes;
  for (int64_t dim : active) {
    for (int64_t axis : (*mapping)[dim]) {
      if (device_mesh_.dim(axis) > 1) axes.insert(axis);
    }
  }
  return {axes.begin(), axes.end()};
}

double ClusterEnvironment::GroupCost(Collective kind, double bytes,
                                     absl::Span<const int64_t> axes,
                                     int64_t group_size) const {
  absl::btree_set<int64_t> physical;
  for (int64_t axis : axes) {
    if (axis >= 0 && axis < device_mesh_.num_dimensions() &&
        device_mesh_.dim(axis) > 1)
      physical.insert(axis);
  }
  if (physical.empty()) return 0;
  if (group_size == 0) {
    group_size = 1;
    for (int64_t axis : physical) group_size *= device_mesh_.dim(axis);
  }
  if (group_size <= 1) return 0;
  const auto& option = auto_sharding_option_;
  const char* op;
  double factor = static_cast<double>(group_size - 1) / group_size;
  switch (kind) {
    case Collective::kGather:
      if (option.force_override_all_gather_cost) return option.all_gather_cost;
      op = "ALL_GATHER";
      break;
    case Collective::kReduce:
      if (option.force_override_all_reduce_cost) return option.all_reduce_cost;
      op = "ALL_REDUCE";
      factor *= 2;
      break;
    case Collective::kScatter:
      if (option.force_override_reduce_scatter_cost)
        return option.reduce_scatter_cost;
      op = "REDUCE_SCATTER";
      break;
    case Collective::kAllToAll:
      if (option.force_override_all_to_all_cost) return option.all_to_all_cost;
      op = "ALL_TO_ALL";
      factor /= group_size;
      break;
  }
  const bool full = group_size == original_device_mesh_.num_elements();
  const std::string prefix = std::string("XLA_AUTO_SHARDING_") + op;
  const std::string alpha = prefix + "_ALPHA";
  const std::string beta = prefix + "_BETA";
  if (full && (physical.size() > 1 || device_mesh_.num_dimensions() == 1)) {
    if (auto measured = CalibratedCollectiveCost(alpha.c_str(), beta.c_str(), 0,
                                                 true, factor, bytes))
      return *measured;
  }
  // With no matching group measurement, use the bottleneck of the actual
  // axes. An equal-sized axis elsewhere in the mesh may be much faster.
  double cost = 0;
  for (int64_t axis : physical) {
    double stage = 0;
    if (group_size != device_mesh_.dim(axis)) {
      stage = CalibratedCollectiveCost(alpha.c_str(), beta.c_str(), axis, false,
                                       factor, bytes)
                  .value_or(std::round(mesh_alpha_[axis] +
                                       mesh_beta_[axis] * factor * bytes));
    } else {
      switch (kind) {
        case Collective::kGather:
          stage = AllGatherCost(bytes, axis);
          break;
        case Collective::kReduce:
          stage = AllReduceCost(bytes, axis);
          break;
        case Collective::kScatter:
          stage = ReduceScatterCost(bytes, axis);
          break;
        case Collective::kAllToAll:
          stage = AllToAllCost(bytes, axis);
          break;
      }
    }
    cost = std::max(cost, stage);
  }
  return cost;
}

double ClusterEnvironment::ReductionCost(const HloSharding& input,
                                         const HloSharding& output,
                                         absl::Span<const int64_t> reduced_dims,
                                         double local_output_bytes) const {
  if (!input.IsTiled()) return 0;
  std::vector<int64_t> output_dims(output.IsTiled() ? output.TiledDataRank()
                                                    : 0);
  std::iota(output_dims.begin(), output_dims.end(), 0);
  const auto kept = TensorAxes(output, output_dims);
  std::vector<int64_t> scatter, reduce;
  double bytes = local_output_bytes;
  for (int64_t axis : TensorAxes(input, reduced_dims)) {
    if (std::find(kept.begin(), kept.end(), axis) != kept.end()) {
      scatter.push_back(axis);
      bytes *= device_mesh_.dim(axis);
    } else {
      reduce.push_back(axis);
    }
  }
  return GroupCost(Collective::kScatter, bytes, scatter) +
         GroupCost(Collective::kReduce, local_output_bytes, reduce);
}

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
          /*flattened_mesh=*/false,
          static_cast<double>(num_devices - 1) / num_devices, num_bytes)) {
    return *calibrated;
  }
  return (round(mesh_alpha_[mesh_dim] + mesh_beta_[mesh_dim] *
                                            (num_devices - 1) / num_devices *
                                            num_bytes) +
          0.1);
}

double ClusterEnvironment::FlatMeshAllGatherCost(double num_bytes) const {
  return GroupCost(Collective::kGather, num_bytes, non_zero_mesh_dims_);
}

double ClusterEnvironment::FlatMeshAllToAllCost(double num_bytes) const {
  return GroupCost(Collective::kAllToAll, num_bytes, non_zero_mesh_dims_);
}

double ClusterEnvironment::FlatMeshCollectivePermuteCost(
    double num_bytes) const {
  if (total_devices_ <= 1) return 0.0;
  if (total_devices_ == original_device_mesh_.num_elements()) {
    if (auto calibrated = CalibratedCollectiveCost(
            "XLA_AUTO_SHARDING_COLLECTIVE_PERMUTE_ALPHA",
            "XLA_AUTO_SHARDING_COLLECTIVE_PERMUTE_BETA", /*axis=*/0,
            /*flattened_mesh=*/true, /*byte_factor=*/1.0, num_bytes)) {
      return *calibrated;
    }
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
    } else {
      cost = std::max(cost,
                      mesh_alpha_[mesh_dim] + mesh_beta_[mesh_dim] * num_bytes);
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

  if (mesh_dim_another != -1) {
    return GroupCost(Collective::kReduce, num_bytes,
                     {mesh_dim, mesh_dim_another});
  }
  if (prof_result_.Enabled()) {
    return prof_result_.EstimateAllReduceCost(cached_replica_groups_[mesh_dim],
                                              num_bytes / 4, "float32");
  }
  const int64_t n = device_mesh_.dim(mesh_dim);
  const double factor = 2.0 * (n - 1) / n;
  if (auto cost = CalibratedCollectiveCost(
          "XLA_AUTO_SHARDING_ALL_REDUCE_ALPHA",
          "XLA_AUTO_SHARDING_ALL_REDUCE_BETA", mesh_dim,
          /*flattened_mesh=*/false, factor, num_bytes))
    return *cost;
  return round(mesh_alpha_[mesh_dim] +
               mesh_beta_[mesh_dim] * factor * num_bytes) +
         0.01;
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
          /*flattened_mesh=*/false,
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
          /*flattened_mesh=*/false,
          static_cast<double>(num_devices - 1) / (num_devices * num_devices),
          num_bytes)) {
    return *calibrated;
  }
  return AllToAllCostUtil(num_bytes, mesh_dim, num_devices);
}

std::optional<double> ClusterEnvironment::DirectPartialReplicationCost(
    const Shape& shape, const HloSharding& src_sharding,
    const HloSharding& dst_sharding) const {
  // Match GSPMD's slice/gather through a compatible device ordering.
  // The replication suffix can split a physical mesh axis (e.g. 8 -> 4x2).
  if (src_sharding.HasPartialReplication()) {
    if (auto sliced = PartialReplicateReshardCompatibleSharding(src_sharding,
                                                                dst_sharding)) {
      if (*sliced == dst_sharding) return 0;
      return TryCollectivePermuteForResharding(shape, *sliced, dst_sharding);
    }
  }
  if (dst_sharding.HasPartialReplication()) {
    if (auto source = PartialReplicateReshardCompatibleSharding(dst_sharding,
                                                                src_sharding)) {
      double cost =
          (*source == src_sharding)
              ? 0
              : TryCollectivePermuteForResharding(shape, src_sharding, *source);
      double bytes = ByteSizeOfShapeWithSharding(shape, *source);
      for (int64_t dim = source->TiledDataRank() - 1; dim >= 0; --dim) {
        const int64_t width =
            source->dimension(dim) / dst_sharding.dimension(dim);
        if (width <= 1) continue;
        const auto& tiles = source->tile_assignment();
        std::vector<int64_t> split(tiles.dimensions().begin(),
                                   tiles.dimensions().end());
        split[dim] /= width;
        split.insert(split.begin() + dim + 1, width);
        cost +=
            GroupCost(Collective::kGather, bytes,
                      ParticipantAxes(tiles.Reshape(split), {dim + 1}), width);
        bytes *= width;
      }
      return cost;
    }
  }
  return std::nullopt;
}

std::optional<double> ClusterEnvironment::ComplexPartialReplicationCost(
    const Shape& shape, const HloSharding& src, const HloSharding& dst) const {
  if (!src.IsTiled() || !dst.IsTiled() || !dst.ReplicateOnLastTileDim() ||
      src.UseNamedShardingLeaf() || dst.UseNamedShardingLeaf() ||
      (src.HasPartialReplication() && !src.ReplicateOnLastTileDim()) ||
      src.TiledDataRank() != dst.TiledDataRank() ||
      src.TiledDataRank() != shape.dimensions().size()) {
    return std::nullopt;
  }

  // This prices one explicitly recognized two-stage route. The stages must
  // each have a direct lowering. In particular, do not recursively apply
  // this helper or guess a route for a padded/halo exchange.
  for (int64_t dim = 0; dim < src.TiledDataRank(); ++dim) {
    if (shape.dimensions(dim) % src.dimension(dim) != 0 ||
        shape.dimensions(dim) % dst.dimension(dim) != 0) {
      return std::nullopt;
    }
  }
  const int64_t in_replicas = src.ReplicationFactor();
  const int64_t out_replicas = dst.ReplicationFactor();
  if (in_replicas == out_replicas) return std::nullopt;

  auto direct = [&](const HloSharding& from,
                    const HloSharding& to) -> std::optional<double> {
    if (from == to) return 0.0;
    if (CanReshardWithCollectivePermute(from, to) ||
        GetReshardAllToAllSourceTargetDims(from, to).has_value()) {
      return TryCollectivePermuteForResharding(shape, from, to);
    }
    return DirectPartialReplicationCost(shape, from, to);
  };
  auto price_via = [&](const HloSharding& intermediate)
      -> std::optional<double> {
    for (int64_t dim = 0; dim < src.TiledDataRank(); ++dim) {
      if (shape.dimensions(dim) % intermediate.dimension(dim) != 0) {
        return std::nullopt;
      }
    }
    auto first = direct(src, intermediate);
    if (!first) return std::nullopt;
    auto second = direct(intermediate, dst);
    if (!second) return std::nullopt;
    return *first + *second;
  };

  // The partitioner first tries replicating an entire source dimension.
  // This transposes the promoted tile into the replication suffix, which
  // differs from simply folding it into the suffix with a reshape.
  if (out_replicas > in_replicas && out_replicas % in_replicas == 0) {
    for (int64_t dim = 0; dim < src.TiledDataRank(); ++dim) {
      if (src.dimension(dim) == out_replicas / in_replicas) {
        return price_via(
            hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(src, {dim}));
      }
    }
  }

  // Match the replication-factor cases in TryComplexReshardHandling.
  // Increasing replication gathers a trailing factor before exchanging the
  // remaining tiles. The exchange may need a final device permutation,
  // and both later stages see the widened local buffer.
  if (out_replicas > in_replicas && out_replicas % in_replicas == 0) {
    const int64_t factor = out_replicas / in_replicas;
    for (int64_t dim = 0; dim < src.TiledDataRank(); ++dim) {
      if (src.dimension(dim) <= dst.dimension(dim) ||
          src.dimension(dim) % factor != 0) {
        continue;
      }
      std::vector<int64_t> dims(src.dimensions().begin(),
                                src.dimensions().end());
      dims[dim] /= factor;
      if (src.ReplicateOnLastTileDim()) {
        dims.back() *= factor;
      } else {
        dims.push_back(factor);
      }
      auto intermediate = HloSharding::PartialTile(
          src.tile_assignment().Reshape(dims));
      if (auto cost = price_via(intermediate)) return cost;
    }
  } else if (in_replicas > out_replicas &&
             in_replicas % out_replicas == 0) {
    const int64_t factor = in_replicas / out_replicas;
    for (int64_t dim = 0; dim < src.TiledDataRank(); ++dim) {
      if (dst.dimension(dim) < src.dimension(dim) * factor ||
          dst.dimension(dim) % (src.dimension(dim) * factor) != 0) {
        continue;
      }
      std::vector<int64_t> dims(src.dimensions().begin(),
                                src.dimensions().end());
      dims[dim] *= factor;
      dims.back() /= factor;
      auto intermediate = HloSharding::PartialTile(
          src.tile_assignment().Reshape(dims));
      if (auto cost = price_via(intermediate)) return cost;
    }
  }
  return std::nullopt;
}

double ClusterEnvironment::ReshardingCostMixedMeshShape(
    const Shape& shape, const HloSharding& src_sharding,
    const HloSharding& dst_sharding) const {
  if (src_sharding == dst_sharding || src_sharding.IsReplicated()) return 0;
  if (dst_sharding.IsReplicated())
    return OverestimateReplicationCost(shape, src_sharding, device_mesh_);
  if (!src_sharding.IsTiled() || !dst_sharding.IsTiled())
    return OverestimateReplicationCost(shape, src_sharding, device_mesh_);
  if (auto direct = DirectPartialReplicationCost(shape, src_sharding,
                                                   dst_sharding)) {
    return *direct;
  }
  if (NonnegativeEnvironmentDouble("XLA_AUTO_SHARDING_PRICE_PARTIAL_ROUTES",
                                   0.0) > 0) {
    if (auto route = ComplexPartialReplicationCost(shape, src_sharding,
                                                    dst_sharding)) {
      return *route;
    }
  }
  absl::StatusOr<std::vector<absl::btree_set<int64_t>>>
      src_tensor_dim_to_mesh_axis = GetTensorDimToMeshDimMixedMeshSharding(
          shape.dimensions().size(), src_sharding, device_mesh_,
          /*consider_reverse_device_meshes=*/true);
  absl::StatusOr<std::vector<absl::btree_set<int64_t>>>
      dst_tensor_dim_to_mesh_axis = GetTensorDimToMeshDimMixedMeshSharding(
          shape.dimensions().size(), dst_sharding, device_mesh_,
          /*consider_reverse_device_meshes=*/true);
  if (!src_tensor_dim_to_mesh_axis.ok() || !dst_tensor_dim_to_mesh_axis.ok()) {
    return TryCollectivePermuteForResharding(shape, src_sharding, dst_sharding);
  }

  // Keep the analytical edge model consistent with GSPMD's actual complex
  // resharding support.  GSPMD cannot currently merge mesh axes that shard
  // different source tensor dimensions into one destination tensor dimension
  // (or perform the inverse split) without first fully replicating the value.
  // ReshardingCostMixedMeshShape previously priced those transitions as a
  // sequence of all-to-alls, even though PartitionedHlo::ReshardNoCache takes
  // its involuntary-full-rematerialization path.  Detect the same many-to-one
  // ownership change and charge the full replication that the backend emits.
  const int64_t rank = src_sharding.TiledDataRank();
  auto has_merged_axis_owners =
      [rank](const std::vector<absl::btree_set<int64_t>>& from,
             const std::vector<absl::btree_set<int64_t>>& to) {
        for (int64_t to_dim = 0; to_dim < rank; ++to_dim) {
          absl::btree_set<size_t> owners;
          for (int64_t mesh_axis : to[to_dim]) {
            for (int64_t from_dim = 0; from_dim < rank; ++from_dim) {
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
    return TryCollectivePermuteForResharding(shape, src_sharding, dst_sharding);
  }

  const auto& src = *src_tensor_dim_to_mesh_axis;
  const auto& dst = *dst_tensor_dim_to_mesh_axis;
  absl::btree_set<int64_t> used;
  for (int d = 0; d < dst_sharding.TiledDataRank(); ++d) {
    used.insert(dst[d].begin(), dst[d].end());
  }
  double cost = 0;
  double bytes = ByteSizeOfShapeWithSharding(shape, src_sharding);
  for (int d = src_sharding.TiledDataRank() - 1; d >= 0; --d) {
    std::vector<int64_t> gather, exchange;
    for (int64_t axis : src[d]) {
      if (dst[d].contains(axis)) continue;
      (used.contains(axis) ? exchange : gather).push_back(axis);
    }
    cost += GroupCost(Collective::kAllToAll, bytes, exchange);
    cost += GroupCost(Collective::kGather, bytes, gather);
    for (int64_t axis : gather) bytes *= device_mesh_.dim(axis);
  }
  return cost;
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
  if (src_dst_pairs.size() == total_devices_ &&
      non_zero_mesh_dims_.size() > 1 && total_devices_ > 1) {
    absl::flat_hash_map<int64_t, int64_t> next;
    for (const auto& [src, dst] : src_dst_pairs) next[src] = dst;
    const bool complete = next.size() == total_devices_;
    int64_t cursor = src_dst_pairs.front().first;
    while (next.contains(cursor)) {
      const int64_t dest = next.at(cursor);
      next.erase(cursor);
      cursor = dest;
    }
    if (complete && next.empty() && cursor == src_dst_pairs.front().first)
      return FlatMeshCollectivePermuteCost(num_bytes);
  }
  double max_cost = 0;
  for (const auto& [src, dst] : src_dst_pairs) {
    if (src == dst) continue;
    if (!device_to_index_map.contains(src) ||
        !device_to_index_map.contains(dst)) {
      return FlatMeshCollectivePermuteCost(num_bytes);
    }
    const auto& from = device_to_index_map.at(src);
    const auto& to = device_to_index_map.at(dst);
    double pair_cost = 0;
    for (int i = 0; i < from.size(); ++i) {
      if (from[i] == to[i]) continue;
      pair_cost += CalibratedCollectiveCost(
                       "XLA_AUTO_SHARDING_COLLECTIVE_PERMUTE_ALPHA",
                       "XLA_AUTO_SHARDING_COLLECTIVE_PERMUTE_BETA", i,
                       device_mesh_.num_dimensions() == 1, 1, num_bytes)
                       .value_or(mesh_alpha_[i] + mesh_beta_[i] * num_bytes);
    }
    max_cost = std::max(max_cost, pair_cost);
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
  double bytes_moved = ByteSizeOfShapeWithSharding(shape, src_sharding);
  double cost = 0.0;
  if (src_sharding.IsTiled() &&
      src_sharding.num_devices() == device_mesh_.num_elements()) {
    // AllGatherShardsInternal walks tensor dimensions in reverse order.
    // A partitioned tensor dimension spanning both axes is one collective.
    // The replication suffix of a partial tile is never gathered.
    for (int64_t dim = src_sharding.TiledDataRank() - 1; dim >= 0; --dim) {
      const int64_t width = src_sharding.dimension(dim);
      if (width <= 1) continue;
      cost += GroupCost(Collective::kGather, bytes_moved,
                        TensorAxes(src_sharding, {dim}), width);
      bytes_moved *= width;
    }
  } else {
    for (int i = 0; i < device_mesh.num_dimensions(); ++i) {
      if (device_mesh.dim(i) <= 1) continue;
      cost += src_sharding.IsSingleDevice() ? AllReduceCost(bytes_moved, i)
                                            : AllGatherCost(bytes_moved, i);
      bytes_moved *= device_mesh.dim(i);
    }
  }
  return cost;
}

double ClusterEnvironment::TryCollectivePermuteForResharding(
    const Shape& shape, const HloSharding& src_spec,
    const HloSharding& dst_spec) const {
  if (dst_spec.IsReplicated() || !src_spec.IsTiled() || !dst_spec.IsTiled()) {
    return OverestimateReplicationCost(shape, src_spec, device_mesh_);
  }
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
    // TryMultipleSourceTargetDims batches divisible, disjoint swaps in
    // target-dimension order. Keep the remaining exchanges sequential.
    using Swap = std::pair<int64_t, int64_t>;
    std::vector<Swap> ordered(src_tgt_dims->begin(), src_tgt_dims->end());
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](Swap a, Swap b) { return a.second < b.second; });
    absl::btree_set<int64_t> seen;
    std::vector<Swap> joined, rest;
    for (auto [from, to] : ordered) {
      if (from >= shape.dimensions().size() ||
          to >= shape.dimensions().size() || seen.contains(from) ||
          seen.contains(to) ||
          shape.dimensions(from) % src_spec.dimension(from) != 0 ||
          shape.dimensions(to) % dst_spec.dimension(to) != 0) {
        rest.emplace_back(from, to);
      } else {
        seen.insert(from);
        seen.insert(to);
        joined.emplace_back(from, to);
      }
    }
    const size_t batch = joined.size() >= 2 ? joined.size() : 0;
    if (batch) {
      ordered = joined;
      ordered.insert(ordered.end(), rest.begin(), rest.end());
    } else
      ordered.assign(src_tgt_dims->begin(), src_tgt_dims->end());
    absl::btree_set<int64_t> batch_axes;
    int64_t batch_width = 1;
    size_t index = 0;
    TileAssignment tiles = src_spec.tile_assignment();
    const double local_bytes = ByteSizeOfShapeWithSharding(shape, src_spec);
    double cost = 0;
    for (const auto& [source_dim, target_dim] : ordered) {
      if (source_dim < 0 || target_dim < 0 ||
          source_dim >= tiles.num_dimensions() ||
          target_dim >= tiles.num_dimensions() || tiles.dim(target_dim) <= 0 ||
          tiles.dim(source_dim) % tiles.dim(target_dim) != 0) {
        return OverestimateReplicationCost(shape, src_spec, device_mesh_);
      }
      const int64_t width = tiles.dim(source_dim) / tiles.dim(target_dim);
      if (width <= 1) continue;
      // The trailing factor moves from source_dim to target_dim. Mirror
      // GetAllToAllSharding so a second exchange sees the updated device order.
      std::vector<int64_t> split,
          swapped(tiles.dimensions().begin(), tiles.dimensions().end());
      int from = -1, to = -1;
      for (int i = 0; i < tiles.num_dimensions(); ++i) {
        if (i == source_dim || i == target_dim) {
          split.push_back(tiles.dim(target_dim));
          if (i == source_dim)
            from = split.size();
          else
            to = split.size();
          split.push_back(i == source_dim ? width : 1);
        } else
          split.push_back(tiles.dim(i));
      }
      std::vector<int> perm(split.size());
      std::iota(perm.begin(), perm.end(), 0);
      std::swap(perm[from], perm[to]);
      std::swap(swapped[source_dim], swapped[target_dim]);
      const auto expanded = tiles.Reshape(split);
      // Identify participants from physical device coordinates. Group size
      // alone cannot distinguish rows and columns on a square mesh.
      auto axes = ParticipantAxes(expanded, {from});
      if (index < batch) {
        batch_axes.insert(axes.begin(), axes.end());
        batch_width *= width;
        if (index + 1 == batch) {
          const std::vector<int64_t> all(batch_axes.begin(), batch_axes.end());
          cost +=
              GroupCost(Collective::kAllToAll, local_bytes, all, batch_width);
        }
      } else {
        cost += GroupCost(Collective::kAllToAll, local_bytes, axes, width);
      }
      ++index;
      tiles = expanded.Transpose(perm).Reshape(swapped);
    }
    if (tiles != dst_spc_device_assignment &&
        tiles.dimensions() == dst_spc_device_assignment.dimensions()) {
      std::vector<std::pair<int64_t, int64_t>> pairs;
      tiles.Each([&](absl::Span<const int64_t> indices, int64_t device) {
        pairs.emplace_back(device, dst_spc_device_assignment(indices));
      });
      cost += CollectivePermuteCost(local_bytes, pairs);
    }
    return cost;
  }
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

  if (dst_spec.IsReplicated()) {
    return OverestimateReplicationCost(shape, src_spec, device_mesh_);
  }
  if (src_spec.IsTiled() && dst_spec.IsTiled() &&
      (CanReshardWithCollectivePermute(src_spec, dst_spec) ||
       GetReshardAllToAllSourceTargetDims(src_spec, dst_spec).has_value())) {
    return TryCollectivePermuteForResharding(shape, src_spec, dst_spec);
  }
  CHECK(!IsUndefined(dst_spec));
  if (!src_spec.IsTiled() || !dst_spec.IsTiled() ||
      src_spec.TiledDataRank() != shape.dimensions().size() ||
      dst_spec.TiledDataRank() != shape.dimensions().size()) {
    return TryCollectivePermuteForResharding(shape, src_spec, dst_spec);
  }
  return ReshardingCostMixedMeshShape(shape, src_spec, dst_spec);
}
}  // namespace spmd
}  // namespace xla

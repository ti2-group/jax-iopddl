/*Copyright 2022 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0(the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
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
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "google/protobuf/repeated_field.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_device_mesh.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_option.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_strategy.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_util.h"
#include "xla/hlo/experimental/auto_sharding/cluster_environment.h"
#include "xla/hlo/experimental/auto_sharding/decode_pricing.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/service/call_graph.h"
#include "xla/service/dot_as_convolution_util.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/sharding_propagation.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/errors.h"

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

bool ExactLocalDotWorkEnabled() {
  const char* mode = std::getenv("XLA_AUTO_SHARDING_LOCAL_DOT_WORK_MODEL");
  if (mode == nullptr || std::string(mode) == "exact_dimensions") return true;
  if (std::string(mode) == "legacy_sqrt_tiles") return false;
  LOG(WARNING) << "Ignoring invalid XLA_AUTO_SHARDING_LOCAL_DOT_WORK_MODEL="
               << mode;
  return true;
}

// Heavy-op strategy enumeration chooses one canonical device order for a
// logical tensor tiling.  GSPMD can relabel that order coherently across the
// operation without moving data.  Requiring identical tile-assignment device
// IDs here invents an all-to-all before and after the dot even when the
// propagated operands and result use the same logical tilings as a native
// strategy under a single mesh relabeling.
bool SameLogicalTiling(const HloSharding& left, const HloSharding& right) {
  if (left.IsReplicated() || right.IsReplicated()) {
    return left.IsReplicated() && right.IsReplicated();
  }
  if (!left.IsTiled() || !right.IsTiled()) {
    return left.WithoutMetadata() == right.WithoutMetadata();
  }
  return absl::c_equal(left.tile_assignment().dimensions(),
                       right.tile_assignment().dimensions()) &&
         left.ReplicateOnLastTileDim() ==
             right.ReplicateOnLastTileDim() &&
         left.subgroup_types() == right.subgroup_types();
}

struct GemmThroughputSample {
  double m;
  double n;
  double k;
  bool lhs_contracting_last;
  bool rhs_contracting_last;
  double flop_per_second;
};

struct DotCoordinates {
  double m;
  double n;
  double k;
  bool lhs_contracting_last;
  bool rhs_contracting_last;
};

struct ConvThroughputSample {
  int kind;
  double batch;
  double spatial;
  double input_channels;
  double output_channels;
  double kernel_spatial;
  double flop_per_second;
};

struct ConvWorkspaceSample {
  int kind;
  double batch;
  double spatial;
  double input_channels;
  double output_channels;
  double kernel_spatial;
  double workspace_bytes;
};

struct ConvCoordinates {
  int kind;
  std::array<double, 5> shape;
};

std::vector<GemmThroughputSample> ParseGemmThroughputTable(const char* key) {
  std::vector<GemmThroughputSample> result;
  const char* cursor = std::getenv(key);
  if (cursor == nullptr) return result;
  while (*cursor != '\0') {
    std::array<double, 6> fields;
    for (size_t field = 0; field < fields.size(); ++field) {
      char* end = nullptr;
      fields[field] = std::strtod(cursor, &end);
      if (end == cursor || !std::isfinite(fields[field]) || fields[field] <= 0 ||
          (field < fields.size() - 1 && *end != ',')) {
        LOG(ERROR) << "Ignoring malformed " << key;
        return {};
      }
      cursor = field < fields.size() - 1 ? end + 1 : end;
    }
    if ((fields[3] != 1 && fields[3] != 2) ||
        (fields[4] != 1 && fields[4] != 2)) {
      LOG(ERROR) << key << " GEMM contracting-position fields must be 1 or 2";
      return {};
    }
    result.push_back({fields[0], fields[1], fields[2], fields[3] == 1,
                      fields[4] == 1, fields[5]});
    if (*cursor == '\0') break;
    if (*cursor != ';') {
      LOG(ERROR) << "Ignoring malformed " << key;
      return {};
    }
    ++cursor;
  }
  return result;
}

const std::vector<GemmThroughputSample>& GemmThroughputTable(PrimitiveType dtype) {
  switch (dtype) {
    case S8: {
      static const auto* table = new std::vector<GemmThroughputSample>(
          ParseGemmThroughputTable("XLA_AUTO_SHARDING_INT8_DOT_THROUGHPUT_TABLE"));
      return *table;
    }
    case F16: {
      static const auto* table = new std::vector<GemmThroughputSample>(
          ParseGemmThroughputTable("XLA_AUTO_SHARDING_F16_DOT_THROUGHPUT_TABLE"));
      return *table;
    }
    case F32: {
      static const auto* table = new std::vector<GemmThroughputSample>(
          ParseGemmThroughputTable("XLA_AUTO_SHARDING_F32_DOT_THROUGHPUT_TABLE"));
      return *table;
    }
    default: {
      static const auto* table = new std::vector<GemmThroughputSample>(
          ParseGemmThroughputTable("XLA_AUTO_SHARDING_DOT_THROUGHPUT_TABLE"));
      return *table;
    }
  }
}

const std::vector<ConvThroughputSample>& ConvThroughputTable() {
  static const std::vector<ConvThroughputSample>* table = [] {
    auto* result = new std::vector<ConvThroughputSample>();
    const char* cursor = std::getenv("XLA_AUTO_SHARDING_CONV_THROUGHPUT_TABLE");
    if (cursor == nullptr || *cursor == '\0') return result;
    while (*cursor != '\0') {
      std::array<double, 7> fields;
      for (size_t field = 0; field < fields.size(); ++field) {
        char* end = nullptr;
        fields[field] = std::strtod(cursor, &end);
        if (end == cursor || !std::isfinite(fields[field]) ||
            fields[field] <= 0 || (field < fields.size() - 1 && *end != ',')) {
          LOG(ERROR) << "Ignoring malformed "
                        "XLA_AUTO_SHARDING_CONV_THROUGHPUT_TABLE";
          result->clear();
          return result;
        }
        cursor = field < fields.size() - 1 ? end + 1 : end;
      }
      if (fields[0] != 1 && fields[0] != 2 && fields[0] != 3) {
        LOG(ERROR) << "Convolution kind must be 1 (forward), 2 "
                      "(backward input), or 3 (backward filter)";
        result->clear();
        return result;
      }
      result->push_back({static_cast<int>(fields[0]), fields[1], fields[2],
                         fields[3], fields[4], fields[5], fields[6]});
      if (*cursor == '\0') break;
      if (*cursor != ';') {
        LOG(ERROR) << "Ignoring malformed "
                      "XLA_AUTO_SHARDING_CONV_THROUGHPUT_TABLE";
        result->clear();
        return result;
      }
      ++cursor;
    }
    return result;
  }();
  return *table;
}

const std::vector<ConvWorkspaceSample>& ConvWorkspaceTable() {
  static const std::vector<ConvWorkspaceSample>* table = [] {
    auto* result = new std::vector<ConvWorkspaceSample>();
    const char* cursor =
        std::getenv("XLA_AUTO_SHARDING_CONV_WORKSPACE_TABLE");
    if (cursor == nullptr || *cursor == '\0') return result;
    while (*cursor != '\0') {
      std::array<double, 7> fields;
      for (size_t field = 0; field < fields.size(); ++field) {
        char* end = nullptr;
        fields[field] = std::strtod(cursor, &end);
        const bool invalid_workspace =
            field == fields.size() - 1 && fields[field] < 0;
        if (end == cursor || !std::isfinite(fields[field]) ||
            (field < fields.size() - 1 && fields[field] <= 0) ||
            invalid_workspace ||
            (field < fields.size() - 1 && *end != ',')) {
          LOG(ERROR) << "Ignoring malformed "
                        "XLA_AUTO_SHARDING_CONV_WORKSPACE_TABLE";
          result->clear();
          return result;
        }
        cursor = field < fields.size() - 1 ? end + 1 : end;
      }
      if (fields[0] != 1 && fields[0] != 2 && fields[0] != 3) {
        LOG(ERROR) << "Convolution workspace kind must be 1 (forward), 2 "
                      "(backward input), or 3 (backward filter)";
        result->clear();
        return result;
      }
      result->push_back({static_cast<int>(fields[0]), fields[1], fields[2],
                         fields[3], fields[4], fields[5], fields[6]});
      if (*cursor == '\0') break;
      if (*cursor != ';') {
        LOG(ERROR) << "Ignoring malformed "
                      "XLA_AUTO_SHARDING_CONV_WORKSPACE_TABLE";
        result->clear();
        return result;
      }
      ++cursor;
    }
    return result;
  }();
  return *table;
}

double LocalDimensionExtent(const Shape& shape, const HloSharding& sharding,
                            int64_t dimension) {
  const int64_t extent = shape.dimensions(dimension);
  if (!sharding.IsTiled() || dimension >= sharding.TiledDataRank()) {
    return extent;
  }
  const int64_t tiles =
      std::max<int64_t>(1, sharding.dimensions().at(dimension));
  return (extent + tiles - 1) / tiles;
}

bool ContractingDimensionsAreLast(
    int64_t rank, const google::protobuf::RepeatedField<int64_t>& dimensions) {
  if (dimensions.empty()) return false;
  std::vector<int64_t> sorted(dimensions.begin(), dimensions.end());
  std::sort(sorted.begin(), sorted.end());
  const int64_t first = rank - static_cast<int64_t>(sorted.size());
  for (size_t index = 0; index < sorted.size(); ++index) {
    if (sorted[index] != first + static_cast<int64_t>(index)) return false;
  }
  return true;
}

std::optional<DotCoordinates> LocalDotMnk(
    const HloInstruction* instruction, absl::Span<const HloSharding> inputs) {
  if (instruction->opcode() != HloOpcode::kDot || inputs.size() < 2 ||
      (instruction->operand(0)->shape().element_type() != BF16 &&
       instruction->operand(0)->shape().element_type() != F16 &&
       instruction->operand(0)->shape().element_type() != F32)) {
    return std::nullopt;
  }
  const auto* dot = Cast<HloDotInstruction>(instruction);
  const auto& dimensions = dot->dot_dimension_numbers();
  auto contains = [](const auto& values, int64_t dimension) {
    for (int64_t value : values) {
      if (value == dimension) return true;
    }
    return false;
  };
  double batch = 1.0;
  double m = 1.0;
  double n = 1.0;
  double k = 1.0;
  const Shape& lhs = dot->operand(0)->shape();
  for (int64_t dimension = 0; dimension < lhs.dimensions().size();
       ++dimension) {
    const double extent = LocalDimensionExtent(lhs, inputs[0], dimension);
    if (contains(dimensions.lhs_batch_dimensions(), dimension)) {
      batch *= extent;
    } else if (contains(dimensions.lhs_contracting_dimensions(), dimension)) {
      k *= extent;
    } else {
      m *= extent;
    }
  }
  const Shape& rhs = dot->operand(1)->shape();
  for (int64_t dimension = 0; dimension < rhs.dimensions().size();
       ++dimension) {
    if (!contains(dimensions.rhs_batch_dimensions(), dimension) &&
        !contains(dimensions.rhs_contracting_dimensions(), dimension)) {
      n *= LocalDimensionExtent(rhs, inputs[1], dimension);
    }
  }
  // The calibration uses ordinary 2D GEMMs. Fold batch into M to obtain the
  // equivalent flattened work shape; a future calibration can add B as a
  // fourth coordinate if batched-kernel behavior proves material.
  return DotCoordinates{
      batch * m, n, k,
      ContractingDimensionsAreLast(lhs.dimensions().size(),
                                   dimensions.lhs_contracting_dimensions()),
      ContractingDimensionsAreLast(rhs.dimensions().size(),
                                   dimensions.rhs_contracting_dimensions())};
}

std::optional<ConvCoordinates> LocalConvCoordinates(
    const HloInstruction* instruction, const HloSharding& output,
    absl::Span<const HloSharding> inputs) {
  if (instruction->opcode() != HloOpcode::kConvolution || inputs.size() < 2 ||
      instruction->operand(0)->shape().element_type() != BF16) {
    return std::nullopt;
  }
  const auto* conv = Cast<HloConvolutionInstruction>(instruction);
  const auto& dimensions = conv->convolution_dimension_numbers();
  const Shape& lhs = conv->operand(0)->shape();
  const Shape& rhs = conv->operand(1)->shape();
  double spatial = 1.0;
  double kernel_spatial = 1.0;
  for (int index = 0; index < dimensions.output_spatial_dimensions_size();
       ++index) {
    spatial *= LocalDimensionExtent(
        conv->shape(), output, dimensions.output_spatial_dimensions(index));
    kernel_spatial *= LocalDimensionExtent(
        rhs, inputs[1], dimensions.kernel_spatial_dimensions(index));
  }
  std::array<double, 5> coordinates = {
      LocalDimensionExtent(lhs, inputs[0], dimensions.input_batch_dimension()),
      spatial,
      LocalDimensionExtent(lhs, inputs[0],
                           dimensions.input_feature_dimension()),
      LocalDimensionExtent(conv->shape(), output,
                           dimensions.output_feature_dimension()),
      kernel_spatial};

  // The frontend expresses gradients as ordinary HLO convolutions.  cuDNN's
  // later kind-assignment pass reinterprets their dimension numbers, so query
  // the calibration using the same logical N,HW,Cin,Cout,KhKw coordinates as
  // the eventual cuDNN call rather than the temporary mathematical encoding.
  int kind = 1;
  if (conv->convolution_kind() == CONVOLUTION_KIND_DGRAD) {
    kind = 2;
  } else if (conv->convolution_kind() == CONVOLUTION_KIND_WGRAD) {
    kind = 3;
  } else if (conv->convolution_kind() == CONVOLUTION_KIND_UNSET) {
    bool has_base_dilation = false;
    bool has_window_dilation = false;
    for (const WindowDimension& dimension : conv->window().dimensions()) {
      has_base_dilation |= dimension.base_dilation() != 1;
      has_window_dilation |= dimension.window_dilation() != 1;
    }
    if (conv->operand(1)->opcode() == HloOpcode::kReverse ||
        has_base_dilation) {
      kind = 2;
    }
    const double lhs_batches = lhs.dimensions(dimensions.input_batch_dimension());
    const double output_batches =
        conv->shape().dimensions(dimensions.output_batch_dimension());
    const double rhs_output_features =
        rhs.dimensions(dimensions.kernel_output_feature_dimension());
    const double output_features =
        conv->shape().dimensions(dimensions.output_feature_dimension());
    // Mirror GPU ConvKindAssignment's 2D backward-filter heuristic. In the
    // mathematical wgrad encoding, the RHS "kernel" spans the activation and
    // the result's spatial dimensions are the small learned filter. Extent
    // equality alone is insufficient: N can equal Cin and Cout is unchanged,
    // which previously made common U-Net gradients look like forward calls.
    int small_kernel_dimensions = 0;
    for (int index = 0;
         index < dimensions.kernel_spatial_dimensions_size(); ++index) {
      if (rhs.dimensions(dimensions.kernel_spatial_dimensions(index)) <=
          conv->shape().dimensions(
              dimensions.output_spatial_dimensions(index))) {
        ++small_kernel_dimensions;
      }
    }
    const bool looks_like_2d_wgrad =
        dimensions.kernel_spatial_dimensions_size() == 2 &&
        (small_kernel_dimensions <= 1 || has_window_dilation);
    if (kind != 2 &&
        (lhs_batches != output_batches ||
         rhs_output_features != output_features || looks_like_2d_wgrad)) {
      kind = 3;
    }
  }
  // GSPMD's partitioning rewrite for a sharded dgrad convolution places
  // slicing/collective instructions between the reverse and the local
  // convolution.  The later GPU kind-assignment pass therefore no longer
  // matches the local operation as dgrad and emits a cuDNN forward
  // convolution.  Price the operation that the backend will actually see.
  // Keeping the pre-GSPMD dgrad kind here can understate V100 scratch space by
  // several GiB because the profiled dgrad algorithm needs no workspace while
  // the corresponding forward algorithm does.
  if (kind == 2 && output.IsTiled()) kind = 1;
  if (kind == 2) {
    coordinates = {coordinates[0], coordinates[1], coordinates[3],
                   coordinates[2], coordinates[4]};
  } else if (kind == 3) {
    coordinates = {coordinates[2], coordinates[4], coordinates[3],
                   coordinates[0], coordinates[1]};
  }
  return ConvCoordinates{kind, coordinates};
}

double EstimateConvWorkspaceBytes(
    const HloInstruction* instruction, const HloSharding& output,
    absl::Span<const HloSharding> inputs) {
  const auto coordinates = LocalConvCoordinates(instruction, output, inputs);
  const auto& samples = ConvWorkspaceTable();
  if (!coordinates || samples.empty()) return 0.0;

  struct Neighbor {
    double distance;
    const ConvWorkspaceSample* sample;
  };
  std::vector<Neighbor> neighbors;
  neighbors.reserve(samples.size());
  for (const ConvWorkspaceSample& sample : samples) {
    if (sample.kind != coordinates->kind) continue;
    const std::array<double, 5> point = {
        sample.batch, sample.spatial, sample.input_channels,
        sample.output_channels, sample.kernel_spatial};
    double squared_distance = 0.0;
    for (size_t index = 0; index < point.size(); ++index) {
      const double delta =
          std::log2(coordinates->shape[index] / point[index]);
      squared_distance += delta * delta;
    }
    neighbors.push_back({std::sqrt(squared_distance), &sample});
  }
  if (neighbors.empty()) return 0.0;
  std::sort(neighbors.begin(), neighbors.end(),
            [](const Neighbor& lhs, const Neighbor& rhs) {
              return lhs.distance < rhs.distance;
            });

  // cuDNN workspaces are algorithm choices rather than smooth throughput
  // curves. Use the closest measured local convolution. When extrapolating
  // to larger channel products, scale the measured workspace up: the large
  // V100 workspaces are proportional to Cin*Cout, and failing to scale would
  // make an unprofiled large sharding look feasible.
  const ConvWorkspaceSample& nearest = *neighbors.front().sample;
  const double query_channels =
      coordinates->shape[2] * coordinates->shape[3];
  const double sample_channels =
      nearest.input_channels * nearest.output_channels;
  return nearest.workspace_bytes *
         std::max(1.0, query_channels / sample_channels);
}

double ShapeDependentFlopsPerSecond(const HloInstruction* instruction,
                                    const HloSharding& output,
                                    absl::Span<const HloSharding> inputs,
                                    PrimitiveType dot_dtype, double fallback,
                                    bool& exact_dot_sample) {
  if (instruction->opcode() == HloOpcode::kConvolution) {
    const char* model = std::getenv("XLA_AUTO_SHARDING_CONV_THROUGHPUT_MODEL");
    if (model == nullptr || std::string(model) == "scalar") return fallback;
    const bool nearest = std::string(model) == "nearest_log_conv";
    const bool idw = std::string(model) == "idw_log_conv";
    if (!nearest && !idw) {
      LOG(WARNING) << "Ignoring invalid "
                      "XLA_AUTO_SHARDING_CONV_THROUGHPUT_MODEL="
                   << model;
      return fallback;
    }
    const auto coordinates = LocalConvCoordinates(instruction, output, inputs);
    const auto& samples = ConvThroughputTable();
    if (!coordinates || samples.empty()) return fallback;
    std::vector<std::pair<double, double>> distances;
    distances.reserve(samples.size());
    for (const ConvThroughputSample& sample : samples) {
      if (sample.kind != coordinates->kind) continue;
      const std::array<double, 5> point = {
          sample.batch, sample.spatial, sample.input_channels,
          sample.output_channels, sample.kernel_spatial};
      double squared_distance = 0.0;
      for (size_t index = 0; index < point.size(); ++index) {
        const double delta =
            std::log2(coordinates->shape[index] / point[index]);
        squared_distance += delta * delta;
      }
      distances.push_back(
          {std::sqrt(squared_distance), sample.flop_per_second});
    }
    if (distances.empty()) return fallback;
    std::sort(distances.begin(), distances.end());
    if (nearest || distances.front().first < 1e-12) {
      return distances.front().second;
    }
    const size_t neighbors = std::min<size_t>(4, distances.size());
    double weight_sum = 0.0;
    double weighted_log_rate = 0.0;
    for (size_t index = 0; index < neighbors; ++index) {
      const double weight =
          1.0 / (distances[index].first * distances[index].first);
      weight_sum += weight;
      weighted_log_rate += weight * std::log(distances[index].second);
    }
    return std::exp(weighted_log_rate / weight_sum);
  }
  const char* model = std::getenv("XLA_AUTO_SHARDING_DOT_THROUGHPUT_MODEL");
  if (model == nullptr || std::string(model) == "scalar") return fallback;
  const bool nearest = std::string(model) == "nearest_log_mnk";
  const bool idw = std::string(model) == "idw_log_mnk";
  if (!nearest && !idw) {
    LOG(WARNING) << "Ignoring invalid "
                    "XLA_AUTO_SHARDING_DOT_THROUGHPUT_MODEL="
                 << model;
    return fallback;
  }
  const auto mnk = LocalDotMnk(instruction, inputs);
  const auto& samples = GemmThroughputTable(dot_dtype);
  if (!mnk || samples.empty()) return fallback;
  std::vector<std::pair<double, double>> distances;
  distances.reserve(samples.size());
  for (const GemmThroughputSample& sample : samples) {
    if (sample.lhs_contracting_last != mnk->lhs_contracting_last ||
        sample.rhs_contracting_last != mnk->rhs_contracting_last) {
      continue;
    }
    const double dm = std::log2(mnk->m / sample.m);
    const double dn = std::log2(mnk->n / sample.n);
    const double dk = std::log2(mnk->k / sample.k);
    distances.push_back(
        {std::sqrt(dm * dm + dn * dn + dk * dk), sample.flop_per_second});
  }
  if (distances.empty()) return fallback;
  std::sort(distances.begin(), distances.end());
  exact_dot_sample = distances.front().first < 1e-12;
  if (nearest || exact_dot_sample) {
    return distances.front().second;
  }
  const size_t neighbors = std::min<size_t>(4, distances.size());
  double weight_sum = 0.0;
  double weighted_log_rate = 0.0;
  for (size_t i = 0; i < neighbors; ++i) {
    const double weight = 1.0 / (distances[i].first * distances[i].first);
    weight_sum += weight;
    weighted_log_rate += weight * std::log(distances[i].second);
  }
  return std::exp(weighted_log_rate / weight_sum);
}

double LocalDimensionRatio(const Shape& shape, const HloSharding& sharding,
                           int64_t dimension) {
  if (!sharding.IsTiled() || dimension >= sharding.TiledDataRank()) return 1.0;
  const int64_t tiles = sharding.dimensions().at(dimension);
  if (tiles <= 1) return 1.0;
  const int64_t extent = shape.dimensions(dimension);
  return static_cast<double>((extent + tiles - 1) / tiles) / extent;
}

double LocalElementRatio(const Shape& shape, const HloSharding& sharding) {
  double ratio = 1.0;
  for (int64_t dimension = 0; dimension < shape.dimensions().size();
       ++dimension) {
    ratio *= LocalDimensionRatio(shape, sharding, dimension);
  }
  return ratio;
}

double LocalFlops(const HloInstruction* instruction,
                  const HloCostAnalysis& analysis, const HloSharding& output,
                  absl::Span<const HloSharding> inputs) {
  const double global_flops = analysis.flop_count(*instruction);
  if (inputs.size() < 2) {
    return global_flops * LocalElementRatio(instruction->shape(), output);
  }
  if (instruction->opcode() == HloOpcode::kConvolution) {
    // HLO represents dgrad and wgrad with dilated/rearranged mathematical
    // convolutions. HloCostAnalysis counts work in that encoding, which can
    // be several times the N*HW*Cin*Cout*K work of the cuDNN call emitted by
    // the GPU backend. LocalConvCoordinates already converts forward, dgrad,
    // and wgrad to the backend's common five-coordinate convention, so use
    // that exact product for both calibrated throughput and FLOP count.
    if (const auto coordinates =
            LocalConvCoordinates(instruction, output, inputs)) {
      double backend_flops = 2.0;
      for (double extent : coordinates->shape) backend_flops *= extent;
      return backend_flops;
    }
    const auto* conv = Cast<HloConvolutionInstruction>(instruction);
    double ratio = LocalElementRatio(instruction->shape(), output);
    ratio *= LocalDimensionRatio(
        conv->operand(0)->shape(), inputs[0],
        conv->convolution_dimension_numbers().input_feature_dimension());
    return global_flops * ratio;
  }
  if (instruction->opcode() != HloOpcode::kDot) {
    return global_flops * LocalElementRatio(instruction->shape(), output);
  }
  const auto* dot = Cast<HloDotInstruction>(instruction);
  double ratio = LocalElementRatio(instruction->shape(), output);
  const auto& dimensions = dot->dot_dimension_numbers();
  for (int64_t dimension : dimensions.lhs_contracting_dimensions()) {
    ratio *=
        LocalDimensionRatio(dot->operand(0)->shape(), inputs[0], dimension);
  }
  return global_flops * ratio;
}

double PartitionedRooflineNanoseconds(const HloInstruction* instruction,
                                      const HloCostAnalysis& analysis,
                                      const HloSharding& output,
                                      absl::Span<const HloSharding> inputs,
                                      double flops_per_second,
                                      double bytes_per_second,
                                      double launch_nanoseconds) {
  if (auto measured = decode_pricing::Dot(*instruction, inputs))
    return *measured;
  const bool is_dot = instruction->opcode() == HloOpcode::kDot;
  const PrimitiveType operand_dtype =
      instruction->operand(0)->shape().element_type();
  // Volta lowers BF16-input, F32-result dots to native F32 GEMMs. An
  // isolated BF16-output probe measures additional conversion kernels that
  // are not part of this dot; its operands are produced by surrounding HLO.
  const bool promoted_dot =
      is_dot && inputs.size() == 2 && operand_dtype == BF16 &&
      instruction->operand(1)->shape().element_type() == BF16 &&
      instruction->shape().element_type() == F32 &&
      PositiveEnvironmentDouble(
          "XLA_AUTO_SHARDING_BF16_BACKEND_BYTES_PER_ELEMENT")
              .value_or(2.0) > 2.0;
  const PrimitiveType dot_dtype = promoted_dot ? F32 : operand_dtype;
  double local_bytes =
      ByteSizeOfShapeWithSharding(instruction->shape(), output);
  for (int i = 0; i < inputs.size(); ++i) {
    local_bytes += (promoted_dot ? 2 : 1) *
                   ByteSizeOfShapeWithSharding(instruction->operand(i)->shape(),
                                                inputs[i]);
  }
  double local_flops;
  if (ExactLocalDotWorkEnabled()) {
    local_flops = LocalFlops(instruction, analysis, output, inputs);
  } else {
    double partition_product = std::max<int64_t>(1, output.NumTiles());
    for (const HloSharding& input : inputs) {
      partition_product *= std::max<int64_t>(1, input.NumTiles());
    }
    local_flops =
        analysis.flop_count(*instruction) / std::sqrt(partition_product);
  }
  double dtype_flops_per_second = flops_per_second;
  if (is_dot && inputs.size() >= 2 && dot_dtype == F16) {
    dtype_flops_per_second = PositiveEnvironmentDouble(
                                 "XLA_AUTO_SHARDING_F16_FLOPS_PER_SECOND")
                                 .value_or(flops_per_second);
  } else if (is_dot && inputs.size() >= 2 && dot_dtype == F32) {
    dtype_flops_per_second = PositiveEnvironmentDouble(
                                 "XLA_AUTO_SHARDING_F32_FLOPS_PER_SECOND")
                                 .value_or(flops_per_second);
  } else if (is_dot && inputs.size() >= 2 && dot_dtype == S8) {
    dtype_flops_per_second = PositiveEnvironmentDouble(
                                 "XLA_AUTO_SHARDING_INT8_OPS_PER_SECOND")
                                 .value_or(flops_per_second);
  }
  bool exact_dot_sample = false;
  const double effective_flops_per_second = ShapeDependentFlopsPerSecond(
      instruction, output, inputs, dot_dtype, dtype_flops_per_second,
      exact_dot_sample);
  if (promoted_dot && exact_dot_sample) {
    // The isolated native GEMM already includes launching the kernel and
    // reading its operands. Use a copy roofline only for interpolated shapes.
    return 1e9 * local_flops / effective_flops_per_second;
  }
  return launch_nanoseconds +
         1e9 * std::max(local_flops / effective_flops_per_second,
                        local_bytes / bytes_per_second);
}

// Contains base functionality common to both DotHandler and ConvHandler.
class HandlerBase {
 public:
  // Add the coherent heavy-op layout produced by ShardingPropagation when
  // normal enumeration contains the same logical tiling but a different
  // physical mesh-axis order. This remains a fully costed solver candidate.
  void MaybeAppendPropagatedStrategy(
      const absl::flat_hash_map<const HloInstruction*, HloSharding>&
          propagation_solution);

 protected:
  HandlerBase(std::unique_ptr<StrategyGroup>& strategy_group,
              StrategyMap& strategy_map, const HloInstruction* ins,
              const int64_t instruction_id,
              const HloInstructionSequence& instruction_sequence,
              const HloCostAnalysis& hlo_cost_analysis,
              const ClusterEnvironment& cluster_env,
              const AutoShardingOption& option, const CallGraph& call_graph)
      : strategy_group_(strategy_group),
        strategy_map_(strategy_map),
        ins_(ins),
        instruction_id_(instruction_id),
        instruction_sequence_(instruction_sequence),
        hlo_cost_analysis_(hlo_cost_analysis),
        cluster_env_(cluster_env),
        option_(option),
        call_graph_(call_graph),
        device_mesh_(cluster_env.device_mesh_),
        lhs_(ins->operand(0)),
        rhs_(ins->operand(1)) {}

  virtual ~HandlerBase() = default;

  void AppendNewStrategy(const std::string& name,
                         const HloSharding& output_spec,
                         absl::Span<const HloSharding> input_specs,
                         double compute_cost, double communication_cost,
                         std::optional<double> calibrated_compute_override =
                             std::nullopt);

  HloSharding CreateInputSpec(const HloInstruction* ins, const DimMap& dim_map,
                              const DeviceMesh& device_mesh) const {
    if (dim_map.empty()) return HloSharding::Replicate();
    std::vector<int64_t> tensor_dims;
    std::vector<std::vector<int64_t>> mesh_dims;
    for (const auto& [tensor_dim, mesh_dim_set] : dim_map) {
      tensor_dims.push_back(tensor_dim);
      mesh_dims.push_back(
          std::vector<int64_t>(mesh_dim_set.begin(), mesh_dim_set.end()));
    }
    return Tile(ins->shape(), tensor_dims, mesh_dims, device_mesh);
  }

  // Given lhs and rhs dim maps, infers a sharding for the output by relying on
  // the sharding_propagation pass.
  void MaybeAppend(
      const std::string& name, const DimMap& lhs_dim_map,
      const DimMap& rhs_dim_map,
      const std::optional<DimMap>& expected_output_dim_map,
      double compute_cost = 0,
      const std::optional<std::function<double(const HloSharding&)>>&
          communication_cost_fn = std::nullopt);

  // Given lhs and rhs dim maps, infers a sharding for the output by relying on
  // the sharding_propagation pass.
  void MaybeAppendInternal(
      const std::string& name, const DimMap& lhs_dim_map,
      const DimMap& rhs_dim_map,
      const std::optional<DimMap>& expected_output_dim_map,
      double compute_cost = 0,
      const std::optional<std::function<double(const HloSharding&)>>&
          communication_cost_fn = std::nullopt);

  // Given an existing (non-allreduce) sharding candidate, generate a
  // corresponding candidate by additionally sharding (if possible) the passed
  // in operand, such that, the generated candidate can trigger all-gather
  // windowed einsum during partitioning.
  virtual void AppendAllGatherWindowedEinsumStrategyForOperand(
      int operand_num, const std::string& name, const DimMap& lhs_dim_map,
      const DimMap& rhs_dim_map, const DimMap& output_dim_map,
      double compute_cost) {}

  // Given an existing (allreduce) sharding candidate, generate a corresponding
  // candidate by additionally sharding (if possible) the dot/conv output, such
  // that, the generated candidate can trigger reduce-scatter windowed einsum
  // during partitioning.
  virtual void AppendReduceScatterWindowedEinsumStrategy(
      const std::string& name, const DimMap& lhs_dim_map,
      const DimMap& rhs_dim_map, const DimMap& output_dim_map,
      double compute_cost) {}

  std::optional<HloSharding> GetShardingFromUser(const HloSharding& lhs_spec,
                                                 const HloSharding& rhs_spec);

  bool IsMeshDimSetNonTrivial(const MeshDimSet& mesh_dim_set) {
    return absl::c_any_of(mesh_dim_set, [&](int mesh_dim) {
      return device_mesh_.dim(mesh_dim) > 1;
    });
  }

  bool IsFullyReplicatedSharding(const DimMap& dim_map,
                                 const DeviceMesh& device_mesh) {
    if (dim_map.empty()) {
      return true;
    }
    for (const auto& [_, mesh_dim_set] : dim_map) {
      if (IsMeshDimSetNonTrivial(mesh_dim_set)) {
        return false;
      }
    }
    return true;
  }

  bool IsFullyReplicatedStrategy(const DimMap& output_dim_map,
                                 const DimMap& lhs_dim_map,
                                 const DimMap& rhs_dim_map,
                                 const DeviceMesh& device_mesh) {
    return IsFullyReplicatedSharding(output_dim_map, device_mesh) &&
           IsFullyReplicatedSharding(lhs_dim_map, device_mesh) &&
           IsFullyReplicatedSharding(rhs_dim_map, device_mesh);
  }

  bool IsFullySharded(const DimMap& dim_map, int num_mesh_dims) {
    int num_mesh_dims_used = 0;
    for (const auto& [_, mesh_dims] : dim_map) {
      num_mesh_dims_used += mesh_dims.size();
    }
    return num_mesh_dims_used >= num_mesh_dims;
  }

  // Sorts strategies in the increasing order of their memory costs. Anecdotal
  // experience suggests that such a sorted list of strategies works better
  void SortStrategies();

  std::unique_ptr<StrategyGroup>& strategy_group_;
  StrategyMap& strategy_map_;
  const HloInstruction* ins_;
  const int64_t instruction_id_;
  const HloInstructionSequence& instruction_sequence_;
  const HloCostAnalysis& hlo_cost_analysis_;
  const ClusterEnvironment& cluster_env_;
  const AutoShardingOption& option_;
  const CallGraph& call_graph_;

  const DeviceMesh& device_mesh_;
  const HloInstruction* lhs_;
  const HloInstruction* rhs_;
};

class DotHandler : public HandlerBase {
 public:
  DotHandler(std::unique_ptr<StrategyGroup>& strategy_group,
             StrategyMap& strategy_map, const HloDotInstruction* ins,
             int64_t instruction_id,
             const HloInstructionSequence& instruction_sequence,
             const HloCostAnalysis& hlo_cost_analysis,
             const ClusterEnvironment& cluster_env,
             const AutoShardingOption& option, const CallGraph& call_graph);

  DotHandler(
      std::unique_ptr<StrategyGroup>& strategy_group, StrategyMap& strategy_map,
      const HloConvolutionInstruction* ins, int64_t instruction_id,
      const HloInstructionSequence& instruction_sequence,
      const HloCostAnalysis& hlo_cost_analysis,
      const dot_as_convolution_util::DotConvolutionDimsInfo& conv_as_dot_dims,
      const ClusterEnvironment& cluster_env, const AutoShardingOption& option,
      const CallGraph& call_graph);

  ~DotHandler() override = default;

  std::string GenerateNameForDotSharding(const DimMap& output_dim_map,
                                         const DimMap& lhs_dim_map);

  void GenerateDotShardingStrategiesFromOutputSharding(
      const DimMap& output_dim_map);

  void AppendAllGatherWindowedEinsumStrategyForOperand(
      int operand_num, const std::string& name, const DimMap& lhs_dim_map,
      const DimMap& rhs_dim_map, const DimMap& output_dim_map,
      double compute_cost) override;

  void AppendReduceScatterWindowedEinsumStrategy(const std::string& name,
                                                 const DimMap& lhs_dim_map,
                                                 const DimMap& rhs_dim_map,
                                                 const DimMap& output_dim_map,
                                                 double compute_cost) override;

  absl::Status RegisterStrategies();

  // Dimension information
  bool is_dot_;
  int64_t space_base_dim_;
  tsl::protobuf::RepeatedField<int64_t> lhs_space_dims_, rhs_space_dims_;
  tsl::protobuf::RepeatedField<int64_t> out_lhs_space_dims_,
      out_rhs_space_dims_;
  tsl::protobuf::RepeatedField<int64_t> lhs_con_dims_;
  tsl::protobuf::RepeatedField<int64_t> rhs_con_dims_;
  tsl::protobuf::RepeatedField<int64_t> lhs_batch_dims_;
  tsl::protobuf::RepeatedField<int64_t> rhs_batch_dims_;
  std::vector<int64_t> out_batch_dims_;
};

class ConvHandler : public HandlerBase {
 public:
  ConvHandler(std::unique_ptr<StrategyGroup>& strategy_group,
              StrategyMap& strategy_map, const HloInstruction* ins,
              int64_t instruction_id,
              const HloInstructionSequence& instruction_sequence,
              const HloCostAnalysis& hlo_cost_analysis,
              const ClusterEnvironment& cluster_env,
              const AutoShardingOption& option, const CallGraph& call_graph);

  ~ConvHandler() override = default;

  void SplitLhsBatchRhsOutchannel();

  void SplitLhsBatchBothInchannel();

  void SplitRhsOutchannelBothInchannel();

  void Add1DDataParallel();

  void SplitDepthwise(bool forward);

  void GenerateConvolutionShardingStrategiesFromOutputSharding(
      const DimMap& output_dim_map);

  double SpatialHaloCommunicationCost(const DimMap& output_dim_map,
                                      const HloSharding& lhs_sharding) const;

  absl::Status RegisterStrategies();

  // Dimension information
  const ConvolutionDimensionNumbers& conv_dnums_;
  int64_t lhs_batch_dim_, lhs_in_channel_dim_;
  int64_t rhs_in_channel_dim_, rhs_out_channel_dim_;
  int64_t out_batch_dim_, out_out_channel_dim_;
};

/************** HandlerBase function definitions **************/

void HandlerBase::MaybeAppendPropagatedStrategy(
    const absl::flat_hash_map<const HloInstruction*, HloSharding>&
        propagation_solution) {
  if (ins_->operand_count() != 2) return;
  const auto output_it = propagation_solution.find(ins_);
  const auto lhs_it = propagation_solution.find(lhs_);
  const auto rhs_it = propagation_solution.find(rhs_);
  if (output_it == propagation_solution.end() ||
      lhs_it == propagation_solution.end() ||
      rhs_it == propagation_solution.end()) {
    return;
  }
  const HloSharding& output = output_it->second;
  const std::array<HloSharding, 2> inputs = {lhs_it->second, rhs_it->second};
  const auto& candidate_inputs =
      strategy_group_->GetStrategyInputShardings();
  for (size_t i = 0; i < candidate_inputs.size(); ++i) {
    const ShardingStrategy& candidate =
        strategy_group_->GetStrategyForInputShardings(i);
    const InputShardings& expected_inputs = candidate_inputs[i];
    if (!PhysicallyEquivalentShardings(candidate.output_sharding, output) ||
        expected_inputs.shardings.size() < 2 ||
        !expected_inputs.shardings[0].has_value() ||
        !expected_inputs.shardings[1].has_value()) {
      continue;
    }
    if (PhysicallyEquivalentShardings(*expected_inputs.shardings[0],
                                      inputs[0]) &&
        PhysicallyEquivalentShardings(*expected_inputs.shardings[1],
                                      inputs[1])) {
      return;
    }
  }

  // A propagated heavy-op assignment is an HLO-boundary contract, not
  // necessarily a native cuBLAS/cuDNN partitioning.  GSPMD implements such a
  // contract by redistributing the operands to one of the native heavy-op
  // layouts, running the operation, and redistributing its result.  Model
  // exactly that lowering and select the cheapest native bridge.  Treating
  // the propagated input/output triple as a free native strategy severely
  // undercounts all-to-alls; requiring an identical native triple incorrectly
  // removes legal and frequently fast GSPMD plans from the solver domain.
  std::optional<double> bridge_compute_cost;
  std::optional<double> bridge_communication_cost;
  double best_bridge_total = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < candidate_inputs.size(); ++i) {
    const ShardingStrategy& candidate =
        strategy_group_->GetStrategyForInputShardings(i);
    const InputShardings& expected_inputs = candidate_inputs[i];
    if (expected_inputs.shardings.size() < 2 ||
        !expected_inputs.shardings[0].has_value() ||
        !expected_inputs.shardings[1].has_value()) {
      continue;
    }
    double communication = candidate.communication_cost;
    if (!SameLogicalTiling(inputs[0], *expected_inputs.shardings[0])) {
      communication += cluster_env_.ReshardingCost(
          lhs_->shape(), inputs[0], *expected_inputs.shardings[0]);
    }
    if (!SameLogicalTiling(inputs[1], *expected_inputs.shardings[1])) {
      communication += cluster_env_.ReshardingCost(
          rhs_->shape(), inputs[1], *expected_inputs.shardings[1]);
    }
    if (!SameLogicalTiling(candidate.output_sharding, output)) {
      communication += cluster_env_.ReshardingCost(
          ins_->shape(), candidate.output_sharding, output);
    }
    const double total = candidate.compute_cost + communication;
    if (total < best_bridge_total) {
      best_bridge_total = total;
      bridge_compute_cost = candidate.compute_cost;
      bridge_communication_cost = communication;
    }
  }
  if (!bridge_compute_cost.has_value() ||
      !bridge_communication_cost.has_value()) {
    VLOG(1) << "No native heavy-op bridge for propagated layout on "
            << ins_->name();
    return;
  }
  AppendNewStrategy(absl::StrCat("propagated-exact ", output.ToString()),
                    output, inputs, /*compute_cost=*/0,
                    *bridge_communication_cost, *bridge_compute_cost);
}

void HandlerBase::AppendNewStrategy(const std::string& name,
                                    const HloSharding& output_spec,
                                    absl::Span<const HloSharding> input_specs,
                                    double compute_cost,
                                    double communication_cost,
                                    std::optional<double>
                                        calibrated_compute_override) {
  ReshardingCosts communication_resharding_costs;
  ReshardingCosts memory_resharding_costs;

  for (int i = 0; i < ins_->operand_count(); ++i) {
    const HloInstruction* operand = ins_->operand(i);
    const Shape& operand_shape = operand->shape();
    const StrategyGroup& operand_strategy_group = *strategy_map_.at(operand);
    std::vector<double> operand_resharding_costs =
        CommunicationReshardingCostVector(
            operand_strategy_group, operand_shape, input_specs[i],
            cluster_env_);

    // GSPMD moves a reshard across a static slice when that avoids first
    // materializing the slice.  For a full-mesh 1-D layout transpose this
    // lowers to one all-to-all of the unsliced parent plus a boundary
    // collective-permute for each slice.  Pricing only the sliced tensor's
    // logical reshard misses both the parent payload and the window exchange
    // (notably gate/up projections), making the expansion look cheaper than
    // an all-reduce plan.  Amortize the shared parent all-to-all over sibling
    // slices and charge each slice's own boundary exchange.
    if (operand->opcode() == HloOpcode::kSlice &&
        operand->operand_count() == 1 &&
        operand->operand(0)->shape().IsArray()) {
      const Shape& parent_shape = operand->operand(0)->shape();
      bool is_proper_slice = false;
      for (int64_t dimension = 0;
           dimension < operand_shape.dimensions().size(); ++dimension) {
        if (operand->slice_starts(dimension) != 0 ||
            operand->slice_limits(dimension) !=
                parent_shape.dimensions(dimension) ||
            operand->slice_strides(dimension) != 1) {
          is_proper_slice = true;
          break;
        }
      }
      if (is_proper_slice) {
        const double sibling_slices = std::max<int64_t>(
            1, std::count_if(
                   operand->operand(0)->users().begin(),
                   operand->operand(0)->users().end(),
                   [](const HloInstruction* user) {
                     return user->opcode() == HloOpcode::kSlice;
                   }));
        for (size_t strategy_index = 0;
             strategy_index < operand_strategy_group.GetStrategies().size();
             ++strategy_index) {
          const HloSharding& source =
              operand_strategy_group.GetStrategies()[strategy_index]
                  .output_sharding;
          if (source == input_specs[i] || source.IsReplicatedOrSingleDevice() ||
              input_specs[i].IsReplicatedOrSingleDevice() ||
              source.NumTiles() != cluster_env_.NumDevices() ||
              input_specs[i].NumTiles() != cluster_env_.NumDevices() ||
              NumTileDimensions(source) != 1 ||
              NumTileDimensions(input_specs[i]) != 1) {
            continue;
          }
          const double parent_local_bytes =
              ByteSizeOfShapeWithSharding(parent_shape, source);
          const double slice_local_bytes =
              ByteSizeOfShapeWithSharding(operand_shape, input_specs[i]);
          const double lowering_cost =
              cluster_env_.FlatMeshAllToAllCost(parent_local_bytes) /
                  sibling_slices +
              cluster_env_.FlatMeshCollectivePermuteCost(slice_local_bytes);
          operand_resharding_costs[strategy_index] = std::max(
              operand_resharding_costs[strategy_index], lowering_cost);
        }
      }
    }
    communication_resharding_costs.push_back(
        std::move(operand_resharding_costs));
    memory_resharding_costs.push_back(MemoryReshardingCostVector(
        operand_strategy_group, operand_shape, input_specs[i], cluster_env_));
  }

  double strategy_compute_cost = compute_cost;
  if (CalibratedRuntimeModelEnabled()) {
    strategy_compute_cost = calibrated_compute_override.value_or(
        EstimateDotOrConvComputeCost(ins_, hlo_cost_analysis_, output_spec,
                                     input_specs, communication_cost));
    // A partitioned contracting dimension and a partitioned output
    // dimension on the same matrix can lead to extra weight traffic and
    // duplicated GEMM work after propagation. Use an optional measured
    // marginal cost per local RHS byte. The bridge strategy already carries
    // the cost of the selected native candidate. Charge execution counts
    // later, exactly once, with the other strategy costs.
    if (!calibrated_compute_override.has_value() &&
        ins_->opcode() == HloOpcode::kDot && input_specs.size() == 2 &&
        ins_->operand(0)->shape().dimensions().size() >= 2 &&
        ins_->operand(1)->shape().dimensions().size() == 2 &&
        ins_->operand(1)->shape().element_type() == BF16 &&
        ins_->dot_dimension_numbers().rhs_batch_dimensions_size() == 0 &&
        ins_->dot_dimension_numbers().rhs_contracting_dimensions_size() == 1 &&
        input_specs[1].IsTiled() && input_specs[1].TiledDataRank() == 2 &&
        input_specs[1].dimension(0) > 1 && input_specs[1].dimension(1) > 1) {
      if (auto price = PositiveEnvironmentDouble(
              "XLA_AUTO_SHARDING_SPLIT_KN_RHS_NS_PER_BYTE")) {
        strategy_compute_cost +=
            *price * ByteSizeOfShapeWithSharding(ins_->operand(1)->shape(),
                                                  input_specs[1]);
      }
    }
    const double safety =
        std::max(1.0, PositiveEnvironmentDouble(
                          "XLA_AUTO_SHARDING_MATERIALIZATION_SAFETY_FACTOR")
                          .value_or(1.1));
    for (int i = 0; i < input_specs.size(); ++i) {
      if (!input_specs[i].ReplicateOnLastTileDim()) continue;
      const double full = ByteSizeOfShape(ins_->operand(i)->shape());
      const double local = ByteSizeOfShapeWithSharding(
          ins_->operand(i)->shape(), input_specs[i]);
      const double materialization_extra = safety * std::max(0.0, full - local);
      // This is a pair-dependent temporary used to materialize an input,
      // not persistent storage for the dot output. Keep strategy.memory_cost
      // equal to the output shard size (an XLA invariant) and charge the
      // temporary to the corresponding solver edge instead.
      for (double& memory_cost : memory_resharding_costs[i]) {
        memory_cost += materialization_extra;
      }
    }
    // On pre-Ampere GPUs XLA lowers BF16 dots/convolutions through FP32
    // cuBLAS/cuDNN buffers.
    // The source HLO still reports two-byte elements, so account for the
    // sharding-dependent promotion buffer on the consumer edge.  This keeps
    // the temporary lifetime at the dot execution rather than incorrectly
    // making it a persistent output allocation.
    const double bf16_backend_bytes =
        PositiveEnvironmentDouble(
            "XLA_AUTO_SHARDING_BF16_BACKEND_BYTES_PER_ELEMENT")
            .value_or(2.0);
    if (bf16_backend_bytes > 2.0) {
      for (int i = 0; i < input_specs.size(); ++i) {
        if (ins_->operand(i)->shape().element_type() != BF16) continue;
        const double local_source_bytes = ByteSizeOfShapeWithSharding(
            ins_->operand(i)->shape(), input_specs[i]);
        // XLA materializes a separate FP32 transpose/convert buffer while the
        // BF16 source remains live.  This is not an in-place replacement, so
        // charge the full backend buffer, not merely (FP32 - BF16).
        const double promotion_extra =
            local_source_bytes * (bf16_backend_bytes / 2.0);
        for (double& memory_cost : memory_resharding_costs[i]) {
          memory_cost += promotion_extra;
        }
      }
      if (!memory_resharding_costs.empty() &&
          ins_->shape().element_type() == BF16) {
        const double local_output_bytes =
            ByteSizeOfShapeWithSharding(ins_->shape(), output_spec);
        const double backend_output =
            local_output_bytes * (bf16_backend_bytes / 2.0);
        // The FP32 result is also a consumer-scoped temporary. Charge it once
        // on one edge while strategy.memory_cost continues to represent the
        // persistent logical BF16 output.
        for (double& memory_cost : memory_resharding_costs.front()) {
          memory_cost += backend_output;
        }
      }
    }
    if (ins_->opcode() == HloOpcode::kConvolution &&
        !memory_resharding_costs.empty()) {
      const double workspace =
          EstimateConvWorkspaceBytes(ins_, output_spec, input_specs);
      if (std::getenv("XLA_AUTO_SHARDING_LOG_CONV_WORKSPACE") != nullptr &&
          (ins_->name() == "conv_general_dilated.255" ||
           ins_->name() == "conv_general_dilated.254" ||
           ins_->name() == "conv_general_dilated.253" ||
           workspace >= 1.0e9)) {
        const auto coordinates =
            LocalConvCoordinates(ins_, output_spec, input_specs);
        LOG(WARNING) << "IOPDDL_CONV_WORKSPACE instruction=" << ins_->name()
                     << " hlo={" << ins_->ToString() << "} output="
                     << output_spec.ToString() << " input0="
                     << input_specs[0].ToString() << " input1="
                     << input_specs[1].ToString() << " kind="
                     << (coordinates ? coordinates->kind : 0) << " shape="
                     << (coordinates ? absl::StrJoin(coordinates->shape, ",")
                                     : "unavailable")
                     << " workspace=" << workspace;
      }
      // Workspace is a consumer-scoped temporary, not a persistent result.
      // Charge it once on one operand edge; adding it to both edges would
      // double-count the same cuDNN allocation.
      for (double& memory_cost : memory_resharding_costs.front()) {
        memory_cost += workspace;
      }
    }
  }

  strategy_group_->AddStrategy(
      ShardingStrategy({output_spec, strategy_compute_cost, communication_cost,
                        static_cast<double>(ByteSizeOfShapeWithSharding(
                            ins_->shape(), output_spec)),
                        communication_resharding_costs,
                        memory_resharding_costs}),
      {name, {input_specs.begin(), input_specs.end()}});
}

// Given lhs and rhs dim maps, infers a sharding for the output by relying
// on the sharding_propagation pass. Given that this is a relatively new
// change (as of 11/2023), we also take an optional expected output dim map
// as an argument, to verify that sharding propagation in fact infers the
// sharding we expect (and to crash if it doesn't).
// TODO(b/309638633) As we build more confidence in this, we should remove
// this expected_output_dim_map argument and fully rely on sharding
// propagation.
void HandlerBase::MaybeAppendInternal(
    const std::string& name, const DimMap& lhs_dim_map,
    const DimMap& rhs_dim_map,
    const std::optional<DimMap>& expected_output_dim_map, double compute_cost,
    const std::optional<std::function<double(const HloSharding&)>>&
        communication_cost_fn) {
  HloSharding lhs_spec = CreateInputSpec(lhs_, lhs_dim_map, device_mesh_);
  HloSharding rhs_spec = CreateInputSpec(rhs_, rhs_dim_map, device_mesh_);
  std::optional<HloSharding> output_spec =
      GetShardingFromUser(lhs_spec, rhs_spec);
  if (output_spec.has_value()) {
    if (expected_output_dim_map.has_value()) {
      HloSharding expected_output_spec =
          CreateInputSpec(ins_, *expected_output_dim_map, device_mesh_);
      // TODO(b/308687597) Once the bug is resolved, we ideally either want
      // have a CHECK statement verifying that the sharding inferred by
      // sharding propagation is in fact what we expect, or we trust sharding
      // propagation's results without the check. b/308687597 currently
      // prevents us from doing so. AutoShardingTest.LargeSize in
      // //third_party/tensorflow/compiler/xla/hlo/experimental/auto_sharding:auto_sharding_test
      // currently fails due to the issue.
      if (*output_spec != expected_output_spec) {
        if (ins_->opcode() == HloOpcode::kConvolution) {
          // GSPMD derives convolution partitioning from the mutually
          // consistent operand and result shardings.  Keeping a candidate
          // whose requested result cannot be inferred from its operands
          // prices one local convolution here but lowers a different one in
          // the partitioner (often a replicated or padded convolution).
          // Such a candidate is not a physical strategy and must not enter
          // the optimizer problem.
          VLOG(2) << "Skipping inconsistent convolution sharding strategy "
                  << name << " for " << ins_->name() << ": inferred "
                  << output_spec->ToString() << ", expected "
                  << expected_output_spec.ToString();
          return;
        }
        if (ins_->opcode() == HloOpcode::kDot) {
          output_spec = expected_output_spec;
          LOG(ERROR)
              << "The sharding inferred by sharding propagation in this case "
                 "does not match the expected sharding for the dot "
                 "instruction. This may be related to b/308687597. Given this "
                 "mismatch, we continue with the expected sharding";
        }
      }
    }
  } else {
    CHECK(expected_output_dim_map.has_value());
    // A convolution strategy that ShardingPropagation cannot realize is not
    // a legal optimizer choice.  Inventing its expected output sharding here
    // can make the WCSP look feasible while GSPMD later materializes padded
    // intermediates hundreds of gigabytes large.  Dots retain the historical
    // expected-sharding fallback; convolution candidates must be verified by
    // the same propagation machinery that lowers them.
    if (ins_->opcode() == HloOpcode::kConvolution) {
      VLOG(2) << "Skipping unrealizable convolution sharding strategy "
              << name << " for " << ins_->name();
      return;
    }
    output_spec = CreateInputSpec(ins_, *expected_output_dim_map, device_mesh_);
    LOG(WARNING)
        << "Sharding propagation could not infer output sharding for:\n  "
        << ins_->ToString() << "\n  LHS Spec: " << lhs_spec
        << "\n  RHS Spec: " << rhs_spec << "\n  Output sharding name: " << name;
  }

  double communication_cost = 0;
  if (communication_cost_fn.has_value()) {
    communication_cost = communication_cost_fn.value()(*output_spec);
  }
  AppendNewStrategy(name, *output_spec, {lhs_spec, rhs_spec}, compute_cost,
                    communication_cost);
}

void HandlerBase::MaybeAppend(
    const std::string& name, const DimMap& lhs_dim_map,
    const DimMap& rhs_dim_map,
    const std::optional<DimMap>& expected_output_dim_map, double compute_cost,
    const std::optional<std::function<double(const HloSharding&)>>&
        communication_cost_fn) {
  MaybeAppendInternal(name, lhs_dim_map, rhs_dim_map, expected_output_dim_map,
                      compute_cost, communication_cost_fn);
  if (ins_->opcode() != HloOpcode::kDot ||
      !option_.generate_windowed_einsum_strategies ||
      !expected_output_dim_map.has_value()) {
    return;
  }
  if (absl::StrContains(name, "allreduce")) {
    CHECK(communication_cost_fn.has_value());
    AppendReduceScatterWindowedEinsumStrategy(
        name, lhs_dim_map, rhs_dim_map, *expected_output_dim_map, compute_cost);
  } else {
    CHECK(!communication_cost_fn.has_value());
    AppendAllGatherWindowedEinsumStrategyForOperand(
        0, name, lhs_dim_map, rhs_dim_map, *expected_output_dim_map,
        compute_cost);
    AppendAllGatherWindowedEinsumStrategyForOperand(
        1, name, lhs_dim_map, rhs_dim_map, *expected_output_dim_map,
        compute_cost);
  }
}

std::optional<HloSharding> HandlerBase::GetShardingFromUser(
    const HloSharding& lhs_spec, const HloSharding& rhs_spec) {
  std::unique_ptr<HloInstruction> ins_clone = ins_->Clone();
  std::unique_ptr<HloInstruction> lhs_clone = lhs_->Clone();
  std::unique_ptr<HloInstruction> rhs_clone = rhs_->Clone();
  ins_clone->clear_sharding();
  lhs_clone->set_sharding(lhs_spec);
  rhs_clone->set_sharding(rhs_spec);
  CHECK_OK(ins_clone->ReplaceOperandWith(0, lhs_clone.get()));
  CHECK_OK(ins_clone->ReplaceOperandWith(1, rhs_clone.get()));
  if (ins_->opcode() == HloOpcode::kConvolution) {
    xla::InferConvolutionShardingFromOperands(
        ins_clone.get(), call_graph_,
        /* may_combine_partial_sharding */ true, /* is_spmd */ true);
  } else {
    xla::InferDotShardingFromOperands(
        ins_clone.get(), call_graph_,
        dot_as_convolution_util::ParseDotGeneralFromDot(ins_clone.get()),
        /* may_combine_partial_sharding/ */ true, /* is_spmd */ true);
  }
  if (!ins_clone->has_sharding()) {
    return std::nullopt;
  }
  return ins_clone->sharding();
}

void HandlerBase::SortStrategies() {
  std::vector<std::pair<ShardingStrategy, InputShardings>> strategy_shardings;
  const auto strategy_input_shardings =
      strategy_group_->GetStrategyInputShardings();
  for (size_t iid = 0; iid < strategy_input_shardings.size(); ++iid) {
    const InputShardings& input_shardings = strategy_input_shardings[iid];
    const ShardingStrategy& strategy =
        strategy_group_->GetStrategyForInputShardings(iid);
    strategy_shardings.push_back({strategy, input_shardings});
  }
  absl::c_stable_sort(
      strategy_shardings,
      [](const std::pair<ShardingStrategy, InputShardings>& s1,
         const std::pair<ShardingStrategy, InputShardings>& s2) {
        if (s1.first.memory_cost == s2.first.memory_cost) {
          return s1.second.name < s2.second.name;
        } else {
          return s1.first.memory_cost < s2.first.memory_cost;
        }
      });
  strategy_group_->ClearStrategies();
  for (const auto& [strategy, input_shardings] : strategy_shardings) {
    strategy_group_->AddStrategy(strategy, input_shardings);
  }
}

/************** DotHandler function definitions **************/

DotHandler::DotHandler(std::unique_ptr<StrategyGroup>& strategy_group,
                       StrategyMap& strategy_map, const HloDotInstruction* ins,
                       const int64_t instruction_id,
                       const HloInstructionSequence& instruction_sequence,
                       const HloCostAnalysis& hlo_cost_analysis,
                       const ClusterEnvironment& cluster_env,
                       const AutoShardingOption& option,
                       const CallGraph& call_graph)
    : HandlerBase(strategy_group, strategy_map, ins, instruction_id,
                  instruction_sequence, hlo_cost_analysis, cluster_env, option,
                  call_graph),
      is_dot_(true),
      space_base_dim_(ins->dot_dimension_numbers().lhs_batch_dimensions_size()),
      lhs_con_dims_(ins->dot_dimension_numbers().lhs_contracting_dimensions()),
      rhs_con_dims_(ins->dot_dimension_numbers().rhs_contracting_dimensions()),
      lhs_batch_dims_(ins->dot_dimension_numbers().lhs_batch_dimensions()),
      rhs_batch_dims_(ins->dot_dimension_numbers().rhs_batch_dimensions()),
      out_batch_dims_(
          ins->dot_dimension_numbers().rhs_batch_dimensions().size()) {
  std::tie(lhs_space_dims_, rhs_space_dims_) =
      GetSpaceDims(lhs_->shape(), rhs_->shape(), ins->dot_dimension_numbers());
  for (int64_t i = 0; i < lhs_space_dims_.size(); ++i) {
    out_lhs_space_dims_.Add(space_base_dim_ + i);
  }
  for (int64_t i = 0; i < rhs_space_dims_.size(); ++i) {
    out_rhs_space_dims_.Add(space_base_dim_ + lhs_space_dims_.size() + i);
  }
  std::iota(out_batch_dims_.begin(), out_batch_dims_.end(), 0);
  CHECK_EQ(lhs_con_dims_.size(), rhs_con_dims_.size());
  CHECK_EQ(lhs_batch_dims_.size(), rhs_batch_dims_.size());
}

DotHandler::DotHandler(
    std::unique_ptr<StrategyGroup>& strategy_group, StrategyMap& strategy_map,
    const HloConvolutionInstruction* ins, const int64_t instruction_id,
    const HloInstructionSequence& instruction_sequence,
    const HloCostAnalysis& hlo_cost_analysis,
    const dot_as_convolution_util::DotConvolutionDimsInfo& conv_as_dot_dims,
    const ClusterEnvironment& cluster_env, const AutoShardingOption& option,
    const CallGraph& call_graph)
    : HandlerBase(strategy_group, strategy_map, ins, instruction_id,
                  instruction_sequence, hlo_cost_analysis, cluster_env, option,
                  call_graph),
      is_dot_(false),
      space_base_dim_(-1) {
  CHECK(conv_as_dot_dims.conv_spatial_dims.empty());

  for (auto dim_idx : conv_as_dot_dims.batch_dims) {
    if (dim_idx.lhs >= 0) lhs_batch_dims_.Add(dim_idx.lhs);
    if (dim_idx.rhs >= 0) rhs_batch_dims_.Add(dim_idx.rhs);
    if (dim_idx.output >= 0) out_batch_dims_.push_back(dim_idx.output);
  }

  for (auto dim_idx : conv_as_dot_dims.contracting_dims) {
    if (dim_idx.lhs >= 0) lhs_con_dims_.Add(dim_idx.lhs);
    if (dim_idx.rhs >= 0) rhs_con_dims_.Add(dim_idx.rhs);
  }

  for (auto dim_idx : conv_as_dot_dims.lhs_non_contracting_dims) {
    if (dim_idx.lhs >= 0) lhs_space_dims_.Add(dim_idx.lhs);
    if (dim_idx.output >= 0) out_lhs_space_dims_.Add(dim_idx.output);
  }

  for (auto dim_idx : conv_as_dot_dims.rhs_non_contracting_dims) {
    if (dim_idx.rhs >= 0) rhs_space_dims_.Add(dim_idx.rhs);
    if (dim_idx.output >= 0) out_rhs_space_dims_.Add(dim_idx.output);
  }
}

std::string ToString(const MeshDimSet& set) { return absl::StrJoin(set, "-"); }
std::string ToString(const DimMap& map) {
  std::vector<std::string> strings;
  for (const auto& [tdim, mdims] : map) {
    strings.push_back(absl::StrCat("[", tdim, ": ", ToString(mdims), "]"));
  }
  return absl::StrJoin(strings, ", ");
}

std::string DotHandler::GenerateNameForDotSharding(const DimMap& output_dim_map,
                                                   const DimMap& lhs_dim_map) {
  std::string name;

  auto append_shardings_for_dims = [&name](absl::Span<const int64_t> out_dims,
                                           const DimMap& dim_map,
                                           absl::string_view identifier) {
    for (size_t i = 0; i < out_dims.size(); ++i) {
      int output_batch_dim = out_dims[i];
      MeshDimSet mesh_dim_set;
      auto it = dim_map.find(output_batch_dim);
      if (it != dim_map.end() && !it->second.empty()) {
        mesh_dim_set = it->second;
      }
      absl::StrAppend(&name, identifier, ToString(mesh_dim_set));
    }
  };

  // Output batch dims
  append_shardings_for_dims(out_batch_dims_, output_dim_map,
                            /*identifier=*/"b");
  // LHS space dims
  append_shardings_for_dims(out_lhs_space_dims_, output_dim_map,
                            /*identifier=*/"ls");
  // RHS space dims
  append_shardings_for_dims(out_rhs_space_dims_, output_dim_map,
                            /*identifier=*/"rs");
  // Contraction dims
  append_shardings_for_dims(lhs_con_dims_, lhs_dim_map,
                            /*identifier=*/"r");

  bool contraction_dim_sharded = false;
  for (size_t i = 0; i < lhs_con_dims_.size(); ++i) {
    if (auto it = lhs_dim_map.find(lhs_con_dims_[i]);
        it != lhs_dim_map.end() && !it->second.empty()) {
      contraction_dim_sharded =
          contraction_dim_sharded || IsMeshDimSetNonTrivial(it->second);
    }
  }

  if (contraction_dim_sharded) {
    absl::StrAppend(&name, "|allreduce");
  }
  return name;
}

void DotHandler::GenerateDotShardingStrategiesFromOutputSharding(
    const DimMap& output_dim_map) {
  // This early return is added to ensure parity with the older strategy
  // generation code. Removing it will only increase the search space.
  for (const auto& [_, mesh_dims] : output_dim_map) {
    if (mesh_dims.size() > 1 &&
        mesh_dims.size() != device_mesh_.num_dimensions()) {
      return;
    }
  }

  DimMap lhs_dim_map, rhs_dim_map;
  absl::flat_hash_set<int> used_mesh_dims;

  // Propagate shardings for batch dimensions
  for (size_t i = 0; i < out_batch_dims_.size(); ++i) {
    int output_batch_dim = out_batch_dims_[i];
    int lhs_batch_dim = lhs_batch_dims_[i];
    int rhs_batch_dim = rhs_batch_dims_[i];
    auto it = output_dim_map.find(output_batch_dim);
    if (it != output_dim_map.end() && !it->second.empty()) {
      const StableSet<int>& mesh_dim_set = it->second;
      used_mesh_dims.insert(mesh_dim_set.begin(), mesh_dim_set.end());
      lhs_dim_map[lhs_batch_dim] = mesh_dim_set;
      rhs_dim_map[rhs_batch_dim] = mesh_dim_set;
    }
  }

  // Propagate shardings for spatial dimensions
  // - LHS space dims
  for (size_t i = 0; i < lhs_space_dims_.size(); ++i) {
    int lhs_space_dim = lhs_space_dims_[i];
    int output_space_dim = out_lhs_space_dims_[i];
    auto it = output_dim_map.find(output_space_dim);
    if (it != output_dim_map.end() && !it->second.empty()) {
      const StableSet<int>& mesh_dim_set = it->second;
      used_mesh_dims.insert(mesh_dim_set.begin(), mesh_dim_set.end());
      lhs_dim_map[lhs_space_dim] = mesh_dim_set;
    }
  }

  // - RHS space dims
  for (size_t i = 0; i < rhs_space_dims_.size(); ++i) {
    int rhs_space_dim = rhs_space_dims_[i];
    int output_space_dim = out_rhs_space_dims_[i];
    auto it = output_dim_map.find(output_space_dim);
    if (it != output_dim_map.end() && !it->second.empty()) {
      const MeshDimSet& mesh_dim_set = it->second;
      used_mesh_dims.insert(mesh_dim_set.begin(), mesh_dim_set.end());
      rhs_dim_map[rhs_space_dim] = mesh_dim_set;
    }
  }

  // Skip fully the replicated strategy here as we add that outside of
  // HandleDot in auto_sharding_strategy.
  // TODO(b/348372403): Consolidate the generation of all dot strategies
  // (including replicated strategies) in one place.
  if (!IsFullyReplicatedStrategy(output_dim_map, lhs_dim_map, rhs_dim_map,
                                 device_mesh_) &&
      // This second condition is added to ensure parity with the older strategy
      // generation code. Removing it will only increase the search space.
      IsFullySharded(output_dim_map, device_mesh_.num_dimensions())) {
    MaybeAppend(GenerateNameForDotSharding(output_dim_map, lhs_dim_map),
                lhs_dim_map, rhs_dim_map, output_dim_map);
  }

  // Generate shardings for contraction dimensions
  if (used_mesh_dims.size() == device_mesh_.num_dimensions()) {
    return;
  }

  std::vector<int> unused_mesh_dims;
  for (size_t i = 0; i < device_mesh_.num_dimensions(); ++i) {
    if (!used_mesh_dims.contains(i) && device_mesh_.dim(i) > 1) {
      unused_mesh_dims.push_back(i);
    }
  }

  if (unused_mesh_dims.empty()) {
    return;
  }

  std::vector<int> reduction_dims(lhs_con_dims_.size());
  std::iota(reduction_dims.begin(), reduction_dims.end(), 0);

  auto split_func = [&](const DimMap& reduction_dim_map) {
    if (reduction_dim_map.empty()) {
      return;
    }

    DimMap lhs_dim_map_with_contractions = lhs_dim_map;
    DimMap rhs_dim_map_with_contractions = rhs_dim_map;
    for (const auto& [reduction_dim_index, mesh_dim_set] : reduction_dim_map) {
      lhs_dim_map_with_contractions
          [lhs_con_dims_[reduction_dims[reduction_dim_index]]] = mesh_dim_set;
      rhs_dim_map_with_contractions
          [rhs_con_dims_[reduction_dims[reduction_dim_index]]] = mesh_dim_set;
    }
    // Skip fully the replicated strategy here as we add that outside of
    // HandleDot in auto_sharding_strategy.
    // TODO: Fix the above
    if (IsFullyReplicatedStrategy(output_dim_map, lhs_dim_map_with_contractions,
                                  rhs_dim_map_with_contractions,
                                  device_mesh_)) {
      return;
    }
    CHECK(!lhs_dim_map_with_contractions.empty());
    CHECK(!rhs_dim_map_with_contractions.empty());

    auto communication_cost_fn = [&](const HloSharding& output_sharding) {
      double memory_cost =
          ByteSizeOfShapeWithSharding(ins_->shape(), output_sharding);
      std::vector<int64_t> axes;
      for (const auto& [_, mesh_dim_set] : reduction_dim_map) {
        axes.insert(axes.end(), mesh_dim_set.begin(), mesh_dim_set.end());
      }
      return cluster_env_.GroupCost(ClusterEnvironment::Collective::kReduce,
                                    memory_cost, axes);
    };

    MaybeAppend(GenerateNameForDotSharding(output_dim_map,
                                           lhs_dim_map_with_contractions),
                lhs_dim_map_with_contractions, rhs_dim_map_with_contractions,
                output_dim_map,
                /*compute_cost=*/0, communication_cost_fn);
  };

  Enumerate(split_func, reduction_dims.size(), unused_mesh_dims,
            option_.allow_mixed_mesh_shape);
}

void DotHandler::AppendAllGatherWindowedEinsumStrategyForOperand(
    int operand_num, const std::string& name, const DimMap& lhs_dim_map,
    const DimMap& rhs_dim_map, const DimMap& output_dim_map,
    double compute_cost) {
  const HloInstruction* operand = ins_->operand(operand_num);
  const DimMap& operand_dim_map = operand_num == 0 ? lhs_dim_map : rhs_dim_map;
  absl::flat_hash_set<int64_t> used_mesh_dims;
  for (const auto& [tensor_dim, mesh_dim_set] : operand_dim_map) {
    used_mesh_dims.insert(mesh_dim_set.begin(), mesh_dim_set.end());
  }
  if (used_mesh_dims.size() == device_mesh_.num_dimensions() ||
      used_mesh_dims.size() == operand->shape().dimensions().size()) {
    return;
  }

  for (int64_t tensor_dim = 0;
       tensor_dim < operand->shape().dimensions().size(); ++tensor_dim) {
    if (auto it = operand_dim_map.find(tensor_dim);
        it != operand_dim_map.end() && IsMeshDimSetNonTrivial(it->second)) {
      continue;
    }
    for (int mesh_dim = 0; mesh_dim < device_mesh_.num_dimensions();
         ++mesh_dim) {
      if (used_mesh_dims.contains(mesh_dim)) {
        continue;
      }
      DimMap further_sharded_dim_map = operand_dim_map;
      further_sharded_dim_map[tensor_dim] = MeshDimSet{mesh_dim};

      auto communication_cost_fn =
          [](const HloSharding& output_sharding) -> double {
        // TODO(331684721): Model costs for windowed einsum
        return 100.0;
      };

      std::string updated_name = absl::StrCat(
          name, absl::StrFormat("|ag_windowed_einsum_o%dt%dm%d", operand_num,
                                tensor_dim, mesh_dim));
      MaybeAppendInternal(
          updated_name,
          operand_num == 0 ? further_sharded_dim_map : lhs_dim_map,
          operand_num == 1 ? further_sharded_dim_map : rhs_dim_map,
          output_dim_map, compute_cost, communication_cost_fn);
    }
  }
}

void DotHandler::AppendReduceScatterWindowedEinsumStrategy(
    const std::string& name, const DimMap& lhs_dim_map,
    const DimMap& rhs_dim_map, const DimMap& output_dim_map,
    double compute_cost) {
  absl::flat_hash_set<int64_t> used_mesh_dims;
  for (const auto& [tensor_dim, mesh_dim_set] : output_dim_map) {
    used_mesh_dims.insert(mesh_dim_set.begin(), mesh_dim_set.end());
  }

  if (used_mesh_dims.size() == device_mesh_.num_dimensions() ||
      used_mesh_dims.size() == ins_->shape().dimensions().size()) {
    return;
  }

  for (int64_t tensor_dim = 0; tensor_dim < ins_->shape().dimensions().size();
       ++tensor_dim) {
    if (auto it = output_dim_map.find(tensor_dim);
        it != output_dim_map.end() && IsMeshDimSetNonTrivial(it->second)) {
      continue;
    }
    for (int mesh_dim = 0; mesh_dim < device_mesh_.num_dimensions();
         ++mesh_dim) {
      if (used_mesh_dims.contains(mesh_dim)) {
        continue;
      }
      DimMap further_sharded_dim_map = output_dim_map;
      further_sharded_dim_map[tensor_dim] = MeshDimSet{mesh_dim};

      auto communication_cost_fn =
          [](const HloSharding& output_sharding) -> double {
        // TODO(331684721): Model costs for windowed einsum
        return 100.0;
      };

      std::string updated_name = absl::StrCat(
          name,
          absl::StrFormat("|rs_windowed_einsum_t%dm%d", tensor_dim, mesh_dim));
      MaybeAppendInternal(updated_name, lhs_dim_map, rhs_dim_map,
                          further_sharded_dim_map, compute_cost,
                          communication_cost_fn);
    }
  }
}

absl::Status DotHandler::RegisterStrategies() {
  std::vector<int> all_mesh_dims(device_mesh_.num_dimensions());
  std::iota(all_mesh_dims.begin(), all_mesh_dims.end(), 0);
  Enumerate(
      /*split_func=*/
      [&](const DimMap& output_dim_map) {
        GenerateDotShardingStrategiesFromOutputSharding(output_dim_map);
      },
      ins_->shape().dimensions().size(), all_mesh_dims,
      option_.allow_mixed_mesh_shape);
  SortStrategies();
  return absl::OkStatus();
}

/************** ConvHandler function definitions **************/

ConvHandler::ConvHandler(std::unique_ptr<StrategyGroup>& strategy_group,
                         StrategyMap& strategy_map, const HloInstruction* ins,
                         const int64_t instruction_id,
                         const HloInstructionSequence& instruction_sequence,
                         const HloCostAnalysis& hlo_cost_analysis,
                         const ClusterEnvironment& cluster_env,
                         const AutoShardingOption& option,
                         const CallGraph& call_graph)
    : HandlerBase(strategy_group, strategy_map, ins, instruction_id,
                  instruction_sequence, hlo_cost_analysis, cluster_env, option,
                  call_graph),
      conv_dnums_(ins->convolution_dimension_numbers()) {
  lhs_batch_dim_ = conv_dnums_.input_batch_dimension();
  lhs_in_channel_dim_ = conv_dnums_.input_feature_dimension();
  rhs_in_channel_dim_ = conv_dnums_.kernel_input_feature_dimension();
  rhs_out_channel_dim_ = conv_dnums_.kernel_output_feature_dimension();
  out_batch_dim_ = conv_dnums_.output_batch_dimension();
  out_out_channel_dim_ = conv_dnums_.output_feature_dimension();
}

void ConvHandler::GenerateConvolutionShardingStrategiesFromOutputSharding(
    const DimMap& output_dim_map) {
  DimMap lhs_dim_map;
  DimMap rhs_dim_map;
  absl::flat_hash_set<int> used_mesh_dims;
  std::string name;

  // Propagate batch dim sharding
  auto it = output_dim_map.find(out_batch_dim_);
  if (it != output_dim_map.end() && IsMeshDimSetNonTrivial(it->second)) {
    const MeshDimSet& mesh_dim_set = it->second;
    lhs_dim_map[lhs_batch_dim_] = mesh_dim_set;
    used_mesh_dims.insert(mesh_dim_set.begin(), mesh_dim_set.end());
    absl::StrAppend(&name, "b", ToString(mesh_dim_set));
  } else {
    absl::StrAppend(&name, "b-1");
  }

  // Propagate out channel dim sharding
  it = output_dim_map.find(out_out_channel_dim_);
  if (it != output_dim_map.end() && IsMeshDimSetNonTrivial(it->second)) {
    const MeshDimSet& mesh_dim_set = it->second;
    rhs_dim_map[rhs_out_channel_dim_] = mesh_dim_set;
    used_mesh_dims.insert(mesh_dim_set.begin(), mesh_dim_set.end());
    absl::StrAppend(&name, "oc", ToString(mesh_dim_set));
  } else {
    absl::StrAppend(&name, "oc-1");
  }

  // Spatial convolution is the important batch-one U-Net case.  Propagate
  // each sharded output spatial dimension to the corresponding LHS spatial
  // dimension; GSPMD lowers this to local convolution plus halo exchange.
  for (int spatial_index = 0;
       spatial_index < conv_dnums_.output_spatial_dimensions_size();
       ++spatial_index) {
    const int64_t output_dimension =
        conv_dnums_.output_spatial_dimensions(spatial_index);
    it = output_dim_map.find(output_dimension);
    if (it == output_dim_map.end() || !IsMeshDimSetNonTrivial(it->second)) {
      continue;
    }
    lhs_dim_map[conv_dnums_.input_spatial_dimensions(spatial_index)] =
        it->second;
    used_mesh_dims.insert(it->second.begin(), it->second.end());
    absl::StrAppend(&name, "sp", spatial_index, "-", ToString(it->second));
  }

  const HloSharding lhs_sharding =
      CreateInputSpec(lhs_, lhs_dim_map, device_mesh_);
  const double halo_cost =
      SpatialHaloCommunicationCost(output_dim_map, lhs_sharding);
  auto halo_cost_fn = [halo_cost](const HloSharding&) { return halo_cost; };
  MaybeAppend(name, lhs_dim_map, rhs_dim_map, output_dim_map,
              /*compute_cost=*/0,
              halo_cost > 0
                  ? std::optional<std::function<double(const HloSharding&)>>(
                        halo_cost_fn)
                  : std::nullopt);

  // Generate shardings for contraction dimensions
  if (used_mesh_dims.size() == device_mesh_.num_dimensions()) {
    return;
  }

  absl::flat_hash_set<int> unused_mesh_dims;
  for (size_t i = 0; i < device_mesh_.num_dimensions(); ++i) {
    if (!used_mesh_dims.contains(i) && device_mesh_.dim(i) > 1) {
      unused_mesh_dims.insert(i);
    }
  }

  if (unused_mesh_dims.empty()) {
    return;
  }

  for (int mesh_dim : unused_mesh_dims) {
    DimMap lhs_dim_map_with_contractions = lhs_dim_map;
    DimMap rhs_dim_map_with_contractions = rhs_dim_map;

    lhs_dim_map_with_contractions[lhs_in_channel_dim_] = MeshDimSet{mesh_dim};
    rhs_dim_map_with_contractions[rhs_in_channel_dim_] = MeshDimSet{mesh_dim};
    const std::string contraction_name =
        absl::StrCat(name, "ic", mesh_dim, "@allreduce");

    auto communication_cost_fn = [&](const HloSharding& output_sharding) {
      return cluster_env_.AllReduceCost(
          ByteSizeOfShapeWithSharding(ins_->shape(), output_sharding),
          mesh_dim);
    };

    MaybeAppend(contraction_name, lhs_dim_map_with_contractions,
                rhs_dim_map_with_contractions, output_dim_map,
                /*compute_cost=*/0, communication_cost_fn);
  }
}

double ConvHandler::SpatialHaloCommunicationCost(
    const DimMap& output_dim_map, const HloSharding& lhs_sharding) const {
  const double scale =
      PositiveEnvironmentDouble("XLA_AUTO_SHARDING_CONV_HALO_COST_SCALE",
                                /*allow_zero=*/true)
          .value_or(1.0);
  if (scale == 0.0) return 0.0;
  const Shape& lhs_shape = lhs_->shape();
  const double local_lhs_bytes =
      ByteSizeOfShapeWithSharding(lhs_shape, lhs_sharding);
  double cost = 0.0;
  for (int spatial_index = 0;
       spatial_index < conv_dnums_.output_spatial_dimensions_size();
       ++spatial_index) {
    const int64_t output_dimension =
        conv_dnums_.output_spatial_dimensions(spatial_index);
    const auto output_it = output_dim_map.find(output_dimension);
    if (output_it == output_dim_map.end()) continue;
    const int64_t input_dimension =
        conv_dnums_.input_spatial_dimensions(spatial_index);
    const double local_extent =
        LocalDimensionExtent(lhs_shape, lhs_sharding, input_dimension);
    const auto& window_dimension = ins_->window().dimensions(spatial_index);
    const int64_t effective_kernel =
        (window_dimension.size() - 1) * window_dimension.window_dilation() + 1;
    const int64_t halo_width = std::max<int64_t>(0, effective_kernel - 1);
    if (halo_width == 0 || local_extent <= 0) continue;
    const double one_sided_halo_bytes =
        local_lhs_bytes / local_extent * halo_width;
    for (int mesh_dimension : output_it->second) {
      if (device_mesh_.dim(mesh_dimension) <= 1) continue;
      // A non-periodic stencil can require one exchange in each direction.
      // AllGatherCost is a conservative topology-aware envelope for one
      // exchange and is available for every calibrated logical mesh axis.
      cost += 2.0 *
              cluster_env_.AllGatherCost(one_sided_halo_bytes, mesh_dimension);
    }
  }
  return scale * cost;
}

absl::Status ConvHandler::RegisterStrategies() {
  // For 1D sharding
  if ((ins_->feature_group_count() ==
           lhs_->shape().dimensions(lhs_in_channel_dim_) &&
       ins_->feature_group_count() ==
           rhs_->shape().dimensions(rhs_out_channel_dim_))) {
    // for depthwise conv
    // SS = SS x S
    // Split batch dim and channel dim
    SplitDepthwise(true);
  } else if ((ins_->batch_group_count() ==
                  lhs_->shape().dimensions(lhs_batch_dim_) &&
              ins_->batch_group_count() ==
                  rhs_->shape().dimensions(rhs_out_channel_dim_))) {
    // for depthwise conv filter_backward
    // SS = SS x S
    // Split batch dim and channel dim
    SplitDepthwise(false);
  }

  std::vector<int> all_mesh_dims(device_mesh_.num_dimensions());
  std::iota(all_mesh_dims.begin(), all_mesh_dims.end(), 0);
  Enumerate(
      [&](const DimMap& output_dim_map) {
        GenerateConvolutionShardingStrategiesFromOutputSharding(output_dim_map);
      },
      ins_->shape().dimensions().size(), all_mesh_dims,
      option_.allow_mixed_mesh_shape);

  SortStrategies();
  return absl::OkStatus();
}

void ConvHandler::SplitDepthwise(bool forward) {
  std::function<void(const DimMap&)> split_func =
      [&](const DimMap& output_dim_map) {
        MeshDimSet out_batch_mesh_dim_set;
        MeshDimSet out_out_channel_mesh_dim_set;
        if (auto it = output_dim_map.find(out_batch_dim_);
            it != output_dim_map.end()) {
          out_batch_mesh_dim_set = it->second;
        }
        if (auto it = output_dim_map.find(out_out_channel_dim_);
            it != output_dim_map.end()) {
          out_out_channel_mesh_dim_set = it->second;
        }
        if (out_batch_mesh_dim_set.empty() ||
            out_out_channel_mesh_dim_set.empty()) {
          return;
        }

        DimMap lhs_dim_map, rhs_dim_map;
        lhs_dim_map[lhs_batch_dim_] =
            forward ? out_batch_mesh_dim_set : out_out_channel_mesh_dim_set;
        lhs_dim_map[lhs_in_channel_dim_] =
            forward ? out_out_channel_mesh_dim_set : out_batch_mesh_dim_set;

        rhs_dim_map[rhs_out_channel_dim_] = out_out_channel_mesh_dim_set;

        MaybeAppend(
            absl::StrCat("b", ToString(out_batch_mesh_dim_set), "oc",
                         ToString(out_out_channel_mesh_dim_set), "|depthwise"),
            lhs_dim_map, rhs_dim_map, output_dim_map);
      };
  std::vector<int> all_mesh_dims(device_mesh_.num_dimensions());
  std::iota(all_mesh_dims.begin(), all_mesh_dims.end(), 0);
  Enumerate(split_func, ins_->shape().dimensions().size(), all_mesh_dims,
            option_.allow_mixed_mesh_shape);
}

}  // namespace

std::string ConvolutionStrategyCostDiagnostics(
    const HloInstruction* instruction, const HloSharding& output,
    const InputShardings& input_shardings) {
  std::vector<HloSharding> inputs;
  inputs.reserve(input_shardings.shardings.size());
  for (const std::optional<HloSharding>& sharding :
       input_shardings.shardings) {
    if (!sharding.has_value()) return "coordinates=unavailable";
    inputs.push_back(*sharding);
  }
  const auto coordinates = LocalConvCoordinates(instruction, output, inputs);
  if (!coordinates.has_value()) return "coordinates=unavailable";
  return absl::StrCat(
      "kind=", coordinates->kind, " coordinates=",
      absl::StrJoin(coordinates->shape, ","), " workspace_bytes=",
      EstimateConvWorkspaceBytes(instruction, output, inputs));
}

double EstimateDotOrConvComputeCost(
    const HloInstruction* instruction, const HloCostAnalysis& analysis,
    const HloSharding& output, absl::Span<const HloSharding> inputs,
    double communication_cost) {
  if (!CalibratedRuntimeModelEnabled()) return 0.0;
  const auto flops =
      PositiveEnvironmentDouble("XLA_AUTO_SHARDING_DEVICE_FLOPS_PER_SECOND");
  const auto bandwidth = PositiveEnvironmentDouble(
      "XLA_AUTO_SHARDING_MEMORY_BANDWIDTH_BYTES_PER_SECOND");
  if (!flops || !bandwidth) return 0.0;
  const double launch =
      PositiveEnvironmentDouble("XLA_AUTO_SHARDING_KERNEL_LAUNCH_NANOSECONDS",
                                true)
          .value_or(0.0);
  const double overlap = std::min(
      1.0,
      PositiveEnvironmentDouble("XLA_AUTO_SHARDING_OVERLAP_FRACTION", true)
          .value_or(0.0));
  const double kernel = PartitionedRooflineNanoseconds(
      instruction, analysis, output, inputs, *flops, *bandwidth, launch);
  return std::max(
      0.0, kernel - overlap * std::min(kernel, communication_cost));
}

// Register strategies for dot instructions.
absl::Status HandleDot(std::unique_ptr<StrategyGroup>& strategy_group,
                       StrategyGroups& strategy_groups,
                       StrategyMap& strategy_map, const HloInstruction* ins,
                       size_t instruction_id,
                       const HloInstructionSequence& instruction_sequence,
                       const HloCostAnalysis& hlo_cost_analysis,
                       const ClusterEnvironment& cluster_env,
                       const AutoShardingOption& option,
                       const CallGraph& call_graph,
                       const absl::flat_hash_map<const HloInstruction*,
                                                 HloSharding>&
                           sharding_propagation_solution) {
  strategy_group = CreateLeafStrategyGroup(instruction_id, ins, strategy_map,
                                           strategy_groups);

  DotHandler handler(strategy_group, strategy_map, Cast<HloDotInstruction>(ins),
                     instruction_id, instruction_sequence, hlo_cost_analysis,
                     cluster_env, option, call_graph);
  TF_RETURN_IF_ERROR(handler.RegisterStrategies());
  handler.MaybeAppendPropagatedStrategy(sharding_propagation_solution);
  return absl::OkStatus();
}

// Register strategies for convolution instructions.
absl::Status HandleConv(std::unique_ptr<StrategyGroup>& strategy_group,
                        StrategyGroups& strategy_groups,
                        StrategyMap& strategy_map, const HloInstruction* ins,
                        size_t instruction_id,
                        const HloInstructionSequence& instruction_sequence,
                        const HloCostAnalysis& hlo_cost_analysis,
                        const ClusterEnvironment& cluster_env,
                        const AutoShardingOption& option,
                        const CallGraph& call_graph,
                        const absl::flat_hash_map<const HloInstruction*,
                                                  HloSharding>&
                            sharding_propagation_solution) {
  strategy_group = CreateLeafStrategyGroup(instruction_id, ins, strategy_map,
                                           strategy_groups);

  const dot_as_convolution_util::DotConvolutionDimsInfo& conv_as_dot_dims =
      dot_as_convolution_util::ParseConvolutionDimsInfo(ins);
  if (conv_as_dot_dims.conv_spatial_dims.empty()) {
    DotHandler handler(strategy_group, strategy_map,
                       Cast<HloConvolutionInstruction>(ins), instruction_id,
                       instruction_sequence, hlo_cost_analysis,
                       conv_as_dot_dims, cluster_env, option, call_graph);
    TF_RETURN_IF_ERROR(handler.RegisterStrategies());
    handler.MaybeAppendPropagatedStrategy(sharding_propagation_solution);

  } else {
    ConvHandler handler(strategy_group, strategy_map, ins, instruction_id,
                        instruction_sequence, hlo_cost_analysis, cluster_env,
                        option, call_graph);
    TF_RETURN_IF_ERROR(handler.RegisterStrategies());
    handler.MaybeAppendPropagatedStrategy(sharding_propagation_solution);
  }
  return absl::OkStatus();
}

}  // namespace spmd
}  // namespace xla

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
#ifndef XLA_HLO_EXPERIMENTAL_AUTO_SHARDING_DECODE_PRICING_H_
#define XLA_HLO_EXPERIMENTAL_AUTO_SHARDING_DECODE_PRICING_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/xla_data.pb.h"

namespace xla::spmd::decode_pricing {

// An optional, target-specific table of per-call GPU times in ns. Each
// layout has its own key. Do not extrapolate between different layouts,
// contraction directions or batch counts. Compilation runs in an isolated
// process with a fixed calibration, as for the other throughput tables.
using Table = absl::flat_hash_map<std::string, double>;
inline Table Parse(const char* text) {
  Table t;
  if (!text || !*text) return t;
  for (absl::string_view row : absl::StrSplit(text, ';')) {
    size_t i = row.find(',');
    double time;
    if (i == 0 || i == absl::string_view::npos ||
        !absl::SimpleAtod(row.substr(i + 1), &time) || !std::isfinite(time) ||
        time <= 0 || !t.emplace(std::string(row.substr(0, i)), time).second)
      return {};
  }
  return t;
}
inline const Table& Prices() {
  static const auto* t =
      new Table(Parse(std::getenv("XLA_AUTO_SHARDING_DECODE_TABLE")));
  return *t;
}
inline std::optional<double> Lookup(const std::string& key) {
  auto it = Prices().find(key);
  if (it == Prices().end()) return std::nullopt;
  return it->second;
}
inline int64_t Extent(const Shape& shape, const HloSharding& sharding,
                      int axis) {
  int64_t n = sharding.IsTiled() ? sharding.dimension(axis) : 1;
  return (shape.dimensions(axis) + n - 1) / n;
}

// Recognize the shared s8 matrix behind a vector product and a row-scaled
// high-precision correction. Prefill matrices and training conversions do
// not meet this pattern.
inline bool RowDequant(const HloInstruction& narrow) {
  if (narrow.opcode() != HloOpcode::kConvert || narrow.user_count() != 1 ||
      narrow.shape().dimensions().size() != 2 ||
      narrow.shape().element_type() != BF16)
    return false;
  const auto* dot = narrow.users().front();
  if (dot->opcode() != HloOpcode::kDot || dot->operand(1) != &narrow ||
      dot->operand(0)->shape().dimensions().size() != 1 ||
      dot->shape().element_type() != F32 ||
      dot->dot_dimension_numbers().rhs_contracting_dimensions_size() != 1 ||
      dot->dot_dimension_numbers().rhs_contracting_dimensions(0) != 1)
    return false;
  const auto* mul = narrow.operand(0);
  if (mul->opcode() != HloOpcode::kMultiply || mul->user_count() != 1 ||
      mul->shape().element_type() != F32)
    return false;
  const int w = mul->operand(0)->opcode() == HloOpcode::kConvert ? 0 : 1;
  const auto* wide = mul->operand(w);
  const auto* scale = mul->operand(1 - w);
  if (wide->opcode() != HloOpcode::kConvert || wide->user_count() != 1 ||
      wide->operand(0)->shape().element_type() != S8 ||
      scale->opcode() != HloOpcode::kBroadcast ||
      scale->dimensions().size() != 1 || scale->dimensions(0) != 0)
    return false;
  for (const auto* sibling : wide->operand(0)->users()) {
    if (sibling->opcode() == HloOpcode::kDot &&
        sibling->operand(1) == wide->operand(0) &&
        sibling->operand(0)->shape().dimensions().size() == 1 &&
        sibling->shape().element_type() == S32 &&
        sibling->dot_dimension_numbers().rhs_contracting_dimensions_size() ==
            1 &&
        sibling->dot_dimension_numbers().rhs_contracting_dimensions(0) == 1)
      return true;
  }
  return false;
}
inline std::optional<double> MatrixPrice(const HloInstruction& op,
                                         const HloSharding& layout,
                                         absl::string_view kind) {
  if (!RowDequant(op)) return std::nullopt;
  // A column partition contracts a smaller local K. The partial dot's
  // all-reduce remains separately priced on the participating mesh axes.
  return Lookup(absl::StrCat(kind, "-", Extent(op.shape(), layout, 0), "-",
                             Extent(op.shape(), layout, 1)));
}
inline std::optional<double> Dot(const HloInstruction& op,
                                 absl::Span<const HloSharding> inputs) {
  if (Prices().empty() || op.opcode() != HloOpcode::kDot || inputs.size() != 2)
    return std::nullopt;
  const auto& l = op.operand(0)->shape();
  const auto& r = op.operand(1)->shape();
  if (l.element_type() != BF16 || r.element_type() != BF16) return std::nullopt;
  if (l.dimensions().size() == 1 && r.dimensions().size() == 2)
    return MatrixPrice(*op.operand(1), inputs[1], "correction");
  if (l.dimensions().size() != 3 || r.dimensions().size() != 3 ||
      op.shape().element_type() != BF16)
    return std::nullopt;
  const auto& d = op.dot_dimension_numbers();
  if (d.lhs_batch_dimensions_size() != 1 ||
      d.rhs_batch_dimensions_size() != 1 ||
      d.lhs_contracting_dimensions_size() != 1 ||
      d.rhs_contracting_dimensions_size() != 1 ||
      d.lhs_batch_dimensions(0) != 1 || d.rhs_batch_dimensions(0) != 0 ||
      d.rhs_contracting_dimensions(0) != 2)
    return std::nullopt;
  int k = d.lhs_contracting_dimensions(0);
  if (k != 0 && k != 2) return std::nullopt;
  // Logical inputs [time, heads, depth] and [heads, queries, k].
  // XLA folds the transpose feeding the probability operand in the value
  // contraction, so the physical cuBLAS RHS is [heads, time, queries].
  int64_t time = Extent(l, inputs[0], 0), heads = Extent(l, inputs[0], 1),
          depth = Extent(l, inputs[0], 2), queries = Extent(r, inputs[1], 1);
  if (heads != Extent(r, inputs[1], 0) ||
      Extent(l, inputs[0], k) != Extent(r, inputs[1], 2))
    return std::nullopt;
  return Lookup(absl::StrCat(k == 0 ? "values-" : "scores-", time, "-", heads,
                             "-", queries, "-", depth));
}
inline std::optional<double> Explicit(const HloInstruction& op,
                                      const HloSharding& layout) {
  if (Prices().empty() || op.opcode() != HloOpcode::kReduce ||
      op.dimensions().size() != 1 || op.dimensions(0) != 3 ||
      op.shape().element_type() != F32 ||
      op.to_apply()->root_instruction()->opcode() != HloOpcode::kAdd)
    return std::nullopt;
  const auto* mul = op.operand(0);
  if (mul->opcode() != HloOpcode::kMultiply ||
      mul->shape().dimensions().size() != 5 ||
      mul->shape().dimensions(0) != 1 ||
      (layout.IsTiled() && layout.dimension(3) != 1))
    return std::nullopt;
  const auto* a = mul->operand(0);
  const auto* b = mul->operand(1);
  if (a->opcode() != HloOpcode::kBroadcast ||
      b->opcode() != HloOpcode::kBroadcast)
    return std::nullopt;
  if (a->dimensions().size() != 3 || b->dimensions().size() != 3)
    return std::nullopt;
  if (a->dimensions(1) == 3) std::swap(a, b);
  if (a->dimensions(0) != 1 || a->dimensions(1) != 2 || a->dimensions(2) != 3 ||
      b->dimensions(0) != 1 || b->dimensions(1) != 3 || b->dimensions(2) != 4)
    return std::nullopt;
  return Lookup(absl::StrCat("explicit-", mul->shape().dimensions(3), "-",
                             Extent(mul->shape(), layout, 1), "-",
                             Extent(mul->shape(), layout, 2), "-",
                             Extent(mul->shape(), layout, 4)));
}
}  // namespace xla::spmd::decode_pricing
#endif

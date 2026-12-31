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

#include "xla/hlo/experimental/auto_sharding/decode_pricing.h"

#include <gtest/gtest.h>

#include <cstdlib>

#include "xla/hlo/ir/hlo_computation.h"
#include "xla/shape_util.h"

namespace xla::spmd::decode_pricing {
namespace {
class DecodePriceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    setenv("XLA_AUTO_SHARDING_DECODE_TABLE",
           "values-8191-2-2-128,601000;scores-8191-2-2-128,35500;fused-576-"
           "36864,140000;fused-4608-4608,139944;correction-576-36864,105000",
           1);
  }
};
TEST_F(DecodePriceTest, MalformedRowsDisableTheOverride) {
  EXPECT_TRUE(Parse(nullptr).empty());
  EXPECT_TRUE(Parse("a,inf").empty());
  EXPECT_TRUE(Parse("a,-1").empty());
  EXPECT_TRUE(Parse("a,3;a,4").empty());
  EXPECT_TRUE(Parse("a,2;b,x").empty());
  EXPECT_EQ(Parse("a,2;b,42").at("b"), 42);
}
TEST_F(DecodePriceTest, KeepsBatchAndContractionDimensions) {
  HloComputation::Builder builder("layout");
  auto arg = [&](int i, const Shape& s) {
    return builder.AddInstruction(
        HloInstruction::CreateParameter(i, s, "p" + std::to_string(i)));
  };
  auto* l = arg(0, ShapeUtil::MakeShape(BF16, {8191, 16, 128}));
  const auto lhs = HloSharding::IotaTile({1, 8, 1});
  const auto rhs = HloSharding::IotaTile({8, 1, 1});
  for (int c : {0, 2}) {
    auto* r = arg(c == 0 ? 1 : 2,
                  ShapeUtil::MakeShape(BF16, {16, 2, c == 0 ? 8191 : 128}));
    DotDimensionNumbers d;
    d.add_lhs_batch_dimensions(1);
    d.add_rhs_batch_dimensions(0);
    d.add_lhs_contracting_dimensions(c);
    d.add_rhs_contracting_dimensions(2);
    auto* op = builder.AddInstruction(HloInstruction::CreateDot(
        ShapeUtil::MakeShape(BF16, {16, c == 0 ? 128 : 8191, 2}), l, r, d, {}));
    EXPECT_EQ(Dot(*op, {lhs, rhs}), c == 0 ? 601000 : 35500);
    EXPECT_FALSE(
        Dot(*op, {HloSharding::Replicate(), HloSharding::Replicate()}));
    EXPECT_FALSE(Dot(*op, {lhs, HloSharding::Replicate()}));
  }
}
TEST_F(DecodePriceTest, RequiresSharedIntegerProjection) {
  HloComputation::Builder b("row");
  auto arg = [&](int i, const Shape& s) {
    return b.AddInstruction(
        HloInstruction::CreateParameter(i, s, "p" + std::to_string(i)));
  };
  auto* w = arg(0, ShapeUtil::MakeShape(S8, {4608, 36864}));
  auto* x = arg(1, ShapeUtil::MakeShape(S8, {36864}));
  auto* f = arg(2, ShapeUtil::MakeShape(BF16, {36864}));
  auto* s = arg(3, ShapeUtil::MakeShape(F32, {4608}));
  Shape matrix = ShapeUtil::MakeShape(F32, {4608, 36864});
  auto* wide = b.AddInstruction(HloInstruction::CreateConvert(matrix, w));
  auto* scale =
      b.AddInstruction(HloInstruction::CreateBroadcast(matrix, s, {0}));
  auto* mul = b.AddInstruction(
      HloInstruction::CreateBinary(matrix, HloOpcode::kMultiply, wide, scale));
  auto* narrow = b.AddInstruction(HloInstruction::CreateConvert(
      ShapeUtil::MakeShape(BF16, {4608, 36864}), mul));
  DotDimensionNumbers d;
  d.add_lhs_contracting_dimensions(0);
  d.add_rhs_contracting_dimensions(1);
  auto* op = b.AddInstruction(HloInstruction::CreateDot(
      ShapeUtil::MakeShape(F32, {4608}), f, narrow, d, {}));
  auto layout = HloSharding::IotaTile({8, 1});
  EXPECT_FALSE(RowDequant(*narrow));
  b.AddInstruction(HloInstruction::CreateDot(ShapeUtil::MakeShape(S32, {4608}),
                                             x, w, d, {}));
  EXPECT_EQ(MatrixPrice(*narrow, layout, "fused"), 140000);
  EXPECT_EQ(Dot(*op, {HloSharding::Replicate(), layout}), 105000);
  EXPECT_EQ(MatrixPrice(*narrow, HloSharding::IotaTile({1, 8}), "fused"),
            139944);
  EXPECT_FALSE(MatrixPrice(*narrow, HloSharding::IotaTile({2, 4}), "fused"));
}
}  // namespace
}  // namespace xla::spmd::decode_pricing

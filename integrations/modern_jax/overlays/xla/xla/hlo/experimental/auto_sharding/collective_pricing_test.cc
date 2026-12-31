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

#include <gtest/gtest.h>

#include <cstdlib>
#include <string>
#include <vector>

#include "xla/hlo/experimental/auto_sharding/auto_sharding_option.h"
#include "xla/hlo/experimental/auto_sharding/cluster_environment.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/shape_util.h"

namespace xla::spmd {
namespace {
using Op = ClusterEnvironment::Collective;

class Pricing : public ::testing::Test {
 protected:
  DeviceMesh mesh{{2, 4}};
  ProfilingResult profile;
  AutoShardingOption options;
  void SetUp() override {
    mesh.FillIota(0);
    setenv("XLA_AUTO_SHARDING_COST_MODEL", "calibrated", 1);
    for (const std::string op : {"ALL_GATHER", "ALL_REDUCE", "REDUCE_SCATTER",
                                 "ALL_TO_ALL", "COLLECTIVE_PERMUTE"}) {
      Set(op, "100:10", "10:1");
      Set("FLAT_" + op, "1000", "2");
    }
  }
  static void Set(const std::string& op, const char* alpha, const char* beta) {
    const std::string prefix = "XLA_AUTO_SHARDING_" + op;
    setenv((prefix + "_ALPHA").c_str(), alpha, 1);
    setenv((prefix + "_BETA").c_str(), beta, 1);
  }
  ClusterEnvironment Make() const {
    return ClusterEnvironment(mesh, mesh, {100., 10.}, {10., 1.}, profile,
                              options);
  }
};

TEST_F(Pricing, FlattenedStrategiesRetainPhysicalGroup) {
  auto env = Make();
  auto flat = HloSharding::IotaTile({1, 8});
  auto shape = ShapeUtil::MakeShape(F32, {8, 16});
  EXPECT_EQ(env.ReshardingCost(shape, flat, HloSharding::Replicate()), 1112);
  EXPECT_EQ(env.ReshardingCost(shape, flat, HloSharding::IotaTile({8, 1})),
            1014);
  EXPECT_EQ(env.AllReduceCost(64, 0, 1), 1224);
  EXPECT_EQ(env.ReductionCost(flat, HloSharding::Replicate(), {1}, 64), 1224);
  EXPECT_EQ(env.ReductionCost(flat, HloSharding::IotaTile({8}), {1}, 8), 1112);
  EXPECT_EQ(env.FlatMeshCollectivePermuteCost(64), 1128);
  EXPECT_EQ(env.ReshardingCost(shape, flat, flat), 0);
  EXPECT_EQ(env.ReshardingCost(shape, HloSharding::Replicate(), flat), 0);
}

TEST_F(Pricing, ActualParticipantsAndPayload) {
  auto env = Make();
  auto shape = ShapeUtil::MakeShape(F32, {8, 16});
  auto grid = HloSharding::IotaTile({2, 4});
  // First gather local 64 bytes, then 256 bytes across hosts.
  EXPECT_EQ(env.ReshardingCost(shape, grid, HloSharding::Replicate()),
            58 + 1380);
  auto partial = HloSharding::PartialTile(TileAssignment({2, 1, 4}));
  EXPECT_EQ(env.ReshardingCost(shape, grid, partial), 58);
  EXPECT_EQ(env.ReshardingCost(shape, partial, grid), 0);
  EXPECT_EQ(env.ReshardingCost(shape, partial, HloSharding::Replicate()), 1380);
  EXPECT_EQ(env.CollectivePermuteCost(64, {{0, 1}, {1, 0}}), 74);
  EXPECT_EQ(env.CollectivePermuteCost(64, {{0, 4}, {4, 0}}), 740);
  EXPECT_EQ(env.CollectivePermuteCost(64, {{0, 0}}), 0);
  EXPECT_EQ(env.GroupCost(Op::kReduce, 64, {1}), 106);
  EXPECT_EQ(env.GroupCost(Op::kScatter, 64, {0}), 420);
  EXPECT_EQ(env.GroupCost(Op::kAllToAll, 64, {1}), 22);
  EXPECT_EQ(env.GroupCost(Op::kGather, 64, {0, 1, 1}), 1112);
}

TEST_F(Pricing, EqualSizedAxesHaveDifferentCosts) {
  mesh.Reshape({2, 2, 2});
  auto env = ClusterEnvironment(mesh, mesh, {100., 10., 1.}, {10., 1., .1},
                                profile, options);
  auto shape = ShapeUtil::MakeShape(F32, {8, 8, 2, 1});
  auto source = HloSharding::IotaTile({2, 2, 2, 1});
  // Move axis zero or axis one into the last tensor dimension.
  auto first = HloSharding::IotaTile({1, 2, 2, 2}, {2, 2, 2}, {1, 2, 0});
  auto second = HloSharding::IotaTile({2, 1, 2, 2}, {2, 2, 2}, {0, 2, 1});
  EXPECT_EQ(env.ReshardingCost(shape, source, first), 260);
  EXPECT_EQ(env.ReshardingCost(shape, source, second), 26);
}

TEST_F(Pricing, GemmaDownProjection) {
  Set("ALL_GATHER", "854713.3816711744:27873.546844246215",
      "0.6702598029547258:0.04807149650787771");
  Set("FLAT_ALL_GATHER", "1077345.594156431", "0.6749384338999338");
  auto env = Make();
  auto shape = ShapeUtil::MakeShape(BF16, {8160, 36864});
  auto flat = HloSharding::IotaTile({1, 8});
  EXPECT_EQ(env.AllGatherCost(75202560, 1), 2739198);
  EXPECT_EQ(env.ReshardingCost(shape, flat, HloSharding::Replicate()),
            45489806);
}

TEST_F(Pricing, MissingFlatRowUsesPhysicalBottleneckAndOverrides) {
  unsetenv("XLA_AUTO_SHARDING_FLAT_ALL_GATHER_ALPHA");
  auto env = Make();
  EXPECT_EQ(env.FlatMeshAllGatherCost(64), 660);
  options.force_override_all_gather_cost = true;
  options.all_gather_cost = 123;
  EXPECT_EQ(env.FlatMeshAllGatherCost(64), 123);
}
TEST_F(Pricing, FlattenedRingAndConcurrentPairsAreDistinct) {
  auto env = Make();
  EXPECT_EQ(
      env.CollectivePermuteCost(
          64, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 0}}),
      1128);
  EXPECT_EQ(
      env.CollectivePermuteCost(
          64, {{0, 4}, {4, 0}, {1, 5}, {5, 1}, {2, 6}, {6, 2}, {3, 7}, {7, 3}}),
      740);
}

TEST_F(Pricing, MixedAndBatchedReshards) {
  auto env = Make();
  auto shape = ShapeUtil::MakeShape(F32, {2, 8, 2, 4});
  auto src = HloSharding::IotaTile({2, 4, 1, 1});
  auto dst = HloSharding::IotaTile({1, 1, 2, 4});
  // Two independent swaps form a single eight-participant all-to-all.
  EXPECT_EQ(env.ReshardingCost(shape, src, dst), 1014);
  auto collapsed = HloSharding::IotaTile({1, 8, 1, 1});
  EXPECT_EQ(env.ReshardingCost(shape, src, collapsed),
            env.ReshardingCost(shape, src, HloSharding::Replicate()));
  EXPECT_EQ(env.ReshardingCost(shape, collapsed, src),
            env.FlatMeshAllGatherCost(64));
}

TEST_F(Pricing, PartialTileSplittingAnAxis) {
  auto env = Make();
  auto shape = ShapeUtil::MakeShape(F32, {8, 16});
  auto src = HloSharding::IotaTile({1, 8});
  auto partial = HloSharding::PartialTile(TileAssignment({1, 4, 2}));
  // Pairs are 0-1, 2-3, 4-5, 6-7. The two-host price is incorrect here.
  EXPECT_EQ(env.ReshardingCost(shape, src, partial), 42);
  EXPECT_EQ(env.ReshardingCost(shape, partial, src), 0);
}

TEST_F(Pricing, PartialReplicationChangesBeforeExchange) {
  auto env = Make();
  auto shape = ShapeUtil::MakeShape(BF16, {36864, 4608});
  auto src = HloSharding::PartialTile(
      TileAssignment({1, 4, 2}, {2, 4}, {1, 0}));
  auto dst = HloSharding::PartialTile(TileAssignment({2, 1, 4}));
  // Without route pricing the model thinks gathering all four local
  // shards, then slicing on the host axis, is the lowered program.
  unsetenv("XLA_AUTO_SHARDING_PRICE_PARTIAL_ROUTES");
  const auto old_cost = env.ReshardingCost(shape, src, dst);
  EXPECT_EQ(old_cost, env.AllGatherCost(84934656, 1));

  setenv("XLA_AUTO_SHARDING_PRICE_PARTIAL_ROUTES", "1", 1);
  // A pair gather widens the shard. The following gather-created operand
  // is exchanged over local pairs, then permuted across hosts. A scaled
  // local gather cannot account for this device permutation.
  const double widened = 169869312;
  EXPECT_GE(env.ReshardingCost(shape, src, dst),
            env.GroupCost(Op::kGather, widened / 2, {1}, 2) +
                env.GroupCost(Op::kAllToAll, widened, {1}, 2) +
                env.CollectivePermuteCost(widened, {{2, 4}, {4, 2}}));
  unsetenv("XLA_AUTO_SHARDING_PRICE_PARTIAL_ROUTES");
}

TEST_F(Pricing, TrueOneDimensionalMesh) {
  mesh.Reshape({8});
  ClusterEnvironment env(mesh, mesh, {10.}, {1.}, profile, options);
  auto shape = ShapeUtil::MakeShape(F32, {8, 16});
  EXPECT_EQ(env.ReshardingCost(shape, HloSharding::IotaTile({8, 1}),
                               HloSharding::Replicate()),
            1112);
  EXPECT_EQ(env.GroupCost(Op::kAllToAll, 64, {0}), 1014);
}
}  // namespace
}  // namespace xla::spmd

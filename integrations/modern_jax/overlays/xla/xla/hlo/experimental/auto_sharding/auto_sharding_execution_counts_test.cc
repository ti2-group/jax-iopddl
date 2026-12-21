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

#include "xla/hlo/experimental/auto_sharding/auto_sharding_util.h"

#include <cstdint>
#include <memory>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/tsl/lib/core/status_test_util.h"

namespace xla {
namespace spmd {
namespace {

class AutoShardingExecutionCountsTest
    : public HloHardwareIndependentTestBase {};

TEST_F(AutoShardingExecutionCountsTest, IncludesCallsNestedInWhileBodies) {
  constexpr absl::string_view kModule = R"(
HloModule call_in_while

add_one {
  value = f32[] parameter(0)
  one = f32[] constant(1)
  ROOT add = f32[] add(value, one)
}

while_cond {
  state = (s32[], f32[]) parameter(0)
  index = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(3)
  ROOT compare = pred[] compare(index, limit), direction=LT
}

while_body {
  state = (s32[], f32[]) parameter(0)
  index = s32[] get-tuple-element(state), index=0
  value = f32[] get-tuple-element(state), index=1
  first = f32[] call(value), to_apply=add_one
  second = f32[] call(first), to_apply=add_one
  one = s32[] constant(1)
  next_index = s32[] add(index, one)
  ROOT result = (s32[], f32[]) tuple(next_index, second)
}

ENTRY main {
  zero = s32[] constant(0)
  value = f32[] constant(0)
  initial = (s32[], f32[]) tuple(zero, value)
  ROOT loop = (s32[], f32[]) while(initial), condition=while_cond,
    body=while_body
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(kModule));

  const auto counts =
      ComputeInstructionExecutionCounts(module.get(), /*estimate=*/7);
  HloComputation* add_one = module->GetComputationWithName("add_one");
  ASSERT_NE(add_one, nullptr);
  // The loop runs three times and invokes the shared callee twice per body.
  EXPECT_EQ(counts.at(add_one->GetInstructionWithName("add")), 6);
  EXPECT_EQ(counts.at(add_one->GetInstructionWithName("one")), 6);
  EXPECT_EQ(counts.at(module->entry_computation()->root_instruction()), 1);
}

TEST_F(AutoShardingExecutionCountsTest,
       CountsCopiedStaticLoopCounterThatAlsoFeedsArrayOperations) {
  constexpr absl::string_view kModule = R"(
HloModule array_counter_user

while_cond {
  state = (s32[], f32[4]) parameter(0)
  index = s32[] get-tuple-element(state), index=0
  duplicate_index = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(3)
  ROOT compare = pred[] compare(index, limit), direction=LT
}

while_body {
  state = (s32[], f32[4]) parameter(0)
  index = s32[] get-tuple-element(state), index=0
  increment_index = s32[] get-tuple-element(state), index=0
  value = f32[4] get-tuple-element(state), index=1
  broadcast = s32[4] broadcast(index), dimensions={}
  converted = f32[4] convert(broadcast)
  next_value = f32[4] add(value, converted)
  one = s32[] constant(1)
  next_index = s32[] add(increment_index, one)
  ROOT result = (s32[], f32[4]) tuple(next_index, next_value)
}

ENTRY main {
  zero = s32[] constant(0)
  copied_zero = s32[] copy(zero)
  value = f32[4] constant({0, 0, 0, 0})
  initial = (s32[], f32[4]) tuple(copied_zero, value)
  ROOT loop = (s32[], f32[4]) while(initial), condition=while_cond,
    body=while_body
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(kModule));

  const auto counts =
      ComputeInstructionExecutionCounts(module.get(), /*estimate=*/7);
  HloComputation* body = module->GetComputationWithName("while_body");
  ASSERT_NE(body, nullptr);
  EXPECT_EQ(counts.at(body->GetInstructionWithName("next_value")), 3);
}

}  // namespace
}  // namespace spmd
}  // namespace xla

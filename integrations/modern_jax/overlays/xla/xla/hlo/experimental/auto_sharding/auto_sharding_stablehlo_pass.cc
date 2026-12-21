/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/experimental/auto_sharding/auto_sharding_stablehlo_pass.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/Extensions/AllExtensions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/transforms/propagation/auto_partitioner_registry.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_device_mesh.h"
#include "xla/hlo/experimental/auto_sharding/auto_sharding_option.h"
#include "xla/hlo/experimental/auto_sharding/stablehlo_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/tile_assignment.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/mlir_hlo/mhlo/IR/register.h"
#include "xla/service/spmd/shardy/sdy_round_trip/dedup_meshes.h"

namespace xla {
namespace spmd {
namespace sdy = ::mlir::sdy;

void RegisterDialectDependencies(mlir::DialectRegistry& registry) {
  // We are loading all dialects here, otherwise the pass will fail in
  // multi-threaded pass manager execution.
  registry.insert<mlir::func::FuncDialect, mlir::mhlo::MhloDialect,
                  mlir::chlo::ChloDialect, sdy::SdyDialect,
                  mlir::stablehlo::StablehloDialect, mlir::shape::ShapeDialect,
                  mlir::tensor::TensorDialect, mlir::arith::ArithDialect,
                  mlir::ub::UBDialect>();
  mlir::func::registerAllExtensions(registry);
  mlir::stablehlo::registerAllDialects(registry);
  mlir::func::registerAllExtensions(registry);
  mlir::mhlo::registerAllMhloDialects(registry);
  registry.insert<mlir::tensor::TensorDialect, mlir::arith::ArithDialect,
                  mlir::shape::ShapeDialect>();
}

namespace {

using ::mlir::ModuleOp;
using ::mlir::StringRef;

bool IsShardyRepresentable(const HloSharding& sharding) {
  if (sharding.IsTuple()) {
    return llvm::all_of(sharding.tuple_elements(), IsShardyRepresentable);
  }
  return sharding.UseNamedShardingLeaf() || !sharding.IsTiled() ||
         AnalyzeTileAssignment(sharding.tile_assignment()).has_value();
}

std::optional<HloSharding> CanonicalizeForShardy(
    const HloSharding& sharding, const DeviceMesh& device_mesh) {
  if (sharding.IsTuple()) {
    std::vector<HloSharding> elements;
    elements.reserve(sharding.tuple_elements().size());
    for (const HloSharding& element : sharding.tuple_elements()) {
      std::optional<HloSharding> canonical =
          CanonicalizeForShardy(element, device_mesh);
      if (!canonical.has_value()) return std::nullopt;
      elements.push_back(std::move(*canonical));
    }
    return HloSharding::FlatTuple(std::move(elements));
  }
  if (IsShardyRepresentable(sharding)) return sharding;
  if (!sharding.IsTiled() || sharding.UseNamedShardingLeaf()) {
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
  if (canonical != sharding || !IsShardyRepresentable(canonical)) {
    return std::nullopt;
  }
  return canonical;
}

absl::Status CanonicalizeHloShardingsForShardy(HloModule* module,
                                                const DeviceMesh& mesh) {
  for (HloComputation* computation : module->computations()) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (!instruction->has_sharding()) continue;
      std::optional<HloSharding> canonical =
          CanonicalizeForShardy(instruction->sharding(), mesh);
      if (!canonical.has_value()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Shardy cannot represent selected sharding for ",
            instruction->name(), ": ", instruction->sharding().ToString()));
      }
      instruction->set_sharding(std::move(*canonical));
    }
  }
  return absl::OkStatus();
}

class AutoShardingWrapperPass
    : public mlir::PassWrapper<AutoShardingWrapperPass,
                               mlir::OperationPass<ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AutoShardingWrapperPass);

  void runOnOperation() final {
    ModuleOp module_op = getOperation();
    mlir::MLIRContext* context = &getContext();
    // Get mesh from Shardy module.
    auto mesh_ops = module_op.getOps<sdy::MeshOp>();
    if (mesh_ops.empty()) {
      module_op.emitError("Auto-sharding requires a Shardy device mesh");
      return signalPassFailure();
    }
    sdy::MeshOp mesh_op_handle;
    if (llvm::hasSingleElement(mesh_ops)) {
      mesh_op_handle = *mesh_ops.begin();
    } else {
      // In case of multiple mesh ops, use the one with the most axes.
      // TODO(b/426573047): Need to support maximal mesh axes.
      LOG(WARNING)
          << "Multiple mesh ops found, using the one with the most axes."
          << "The other mesh ops will be dropped";
      mesh_op_handle = *std::max_element(
          mesh_ops.begin(), mesh_ops.end(), [](sdy::MeshOp a, sdy::MeshOp b) {
            return a.getMesh().getAxes().size() < b.getMesh().getAxes().size();
          });
    }
    sdy::MeshAttr sdy_mesh = mesh_op_handle.getMesh();

    // Shardy -> HLO
    absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo_module_or_status =
        ConvertShardyToHlo(getOperation());
    if (!hlo_module_or_status.ok()) {
      LOG(ERROR) << "Shardy to HLO conversion failed: "
                 << hlo_module_or_status.status();
      return signalPassFailure();
    }

    std::unique_ptr<xla::HloModule> hlo_module =
        std::move(hlo_module_or_status.value());

    // Invoke AutoSharding on the HLO module.
    mlir::ArrayRef<sdy::MeshAxisAttr> axes = sdy_mesh.getAxes();
    std::vector<int64_t> device_mesh_shape;
    for (sdy::MeshAxisAttr axis : axes) {
      device_mesh_shape.push_back(axis.getSize());
    }
    AutoShardingOption option;
    option.enable = true;
    option.device_mesh_shape = device_mesh_shape;
    if (const char* value =
            std::getenv("XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES")) {
      errno = 0;
      char* end = nullptr;
      const long long parsed = std::strtoll(value, &end, 10);
      if (errno != 0 || end == value || *end != '\0' || parsed <= 0) {
        LOG(ERROR) << "Invalid XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES: "
                   << value;
        return signalPassFailure();
      }
      option.memory_budget_per_device = parsed;
      // IOPDDL models the memory limit as a hard constraint. Use the same
      // semantics for the reference solver to keep backend ablations fair.
      option.memory_overbudget_coeff = -1.0;
      option.memory_budget_ratio = -1.0;
    }
    if (const char* value =
            std::getenv("XLA_AUTO_SHARDING_TIMEOUT_SECONDS")) {
      errno = 0;
      char* end = nullptr;
      const long long parsed = std::strtoll(value, &end, 10);
      if (errno != 0 || end == value || *end != '\0' || parsed <= 0) {
        LOG(ERROR) << "Invalid XLA_AUTO_SHARDING_TIMEOUT_SECONDS: " << value;
        return signalPassFailure();
      }
      option.solver_timeout_in_seconds = parsed;
    }
    if (const char* value = std::getenv(
            "XLA_AUTO_SHARDING_CAPTURE_PROPAGATION_PLAN")) {
      if (value[0] == '1' && value[1] == '\0') {
        // Capture ShardingPropagation's independently produced plan as
        // request metadata. The normal solver objective ignores departure
        // costs, so this does not seed or otherwise alter IOPDDL search.
        option.use_sharding_propagation_for_default_shardings = true;
      } else if (!(value[0] == '0' && value[1] == '\0')) {
        LOG(ERROR) << "Invalid XLA_AUTO_SHARDING_CAPTURE_PROPAGATION_PLAN: "
                   << value << " (expected 0 or 1)";
        return signalPassFailure();
      }
    }
    auto parse_mesh_costs = [&](const char* variable,
                                std::vector<double>* output) -> bool {
      const char* value = std::getenv(variable);
      if (value == nullptr || *value == '\0') return true;
      output->clear();
      const char* cursor = value;
      while (*cursor != '\0') {
        errno = 0;
        char* end = nullptr;
        const double parsed = std::strtod(cursor, &end);
        if (errno != 0 || end == cursor || !std::isfinite(parsed) ||
            parsed < 0) {
          LOG(ERROR) << "Invalid " << variable << ": " << value;
          return false;
        }
        output->push_back(parsed);
        if (*end == '\0') break;
        if (*end != ',' && *end != ':') {
          LOG(ERROR) << "Invalid " << variable << ": " << value
                     << " (expected comma- or colon-separated numbers)";
          return false;
        }
        cursor = end + 1;
      }
      if (output->size() != device_mesh_shape.size()) {
        // Shardy canonicalizes a mesh to [product(original_shape)] when every
        // surviving sharding combines all logical axes on one tensor
        // dimension.  Use the separately measured full-mesh all-reduce model
        // for that physical representation; taking axis zero from the 2-D
        // profile would be a topology error.
        if (device_mesh_shape.size() == 1 && output->size() > 1) {
          const char* flat_variable =
              std::string(variable) == "XLA_AUTO_SHARDING_MESH_ALPHA"
                  ? "XLA_AUTO_SHARDING_FLAT_MESH_ALPHA"
                  : "XLA_AUTO_SHARDING_FLAT_MESH_BETA";
          const char* flat_value = std::getenv(flat_variable);
          if (flat_value != nullptr && *flat_value != '\0') {
            errno = 0;
            char* end = nullptr;
            const double parsed = std::strtod(flat_value, &end);
            if (errno == 0 && end != flat_value && *end == '\0' &&
                std::isfinite(parsed) && parsed >= 0) {
              output->assign(1, parsed);
              return true;
            }
          }
          LOG(ERROR) << "Invalid or missing " << flat_variable
                     << " for flattened physical mesh";
          return false;
        }
        LOG(ERROR) << "Invalid " << variable << ": expected "
                   << device_mesh_shape.size() << " values, got "
                   << output->size();
        return false;
      }
      return true;
    };
    if (!parse_mesh_costs("XLA_AUTO_SHARDING_MESH_ALPHA",
                          &option.device_mesh_alpha) ||
        !parse_mesh_costs("XLA_AUTO_SHARDING_MESH_BETA",
                          &option.device_mesh_beta)) {
      return signalPassFailure();
    }
    // Resharding can require a pair-dependent temporary buffer which is not
    // included in a node strategy's memory cost. Model it by default; keep
    // the legacy node-only model available as an explicit ablation.
    option.model_resharding_memory_costs = true;
    if (const char* value = std::getenv(
            "XLA_AUTO_SHARDING_MODEL_RESHARDING_MEMORY")) {
      if (value[0] == '0' && value[1] == '\0') {
        option.model_resharding_memory_costs = false;
      } else if (!(value[0] == '1' && value[1] == '\0')) {
        LOG(ERROR)
            << "Invalid XLA_AUTO_SHARDING_MODEL_RESHARDING_MEMORY: "
            << value << " (expected 0 or 1)";
        return signalPassFailure();
      }
    }
    // Enumerate layouts that map several physical mesh axes to one tensor
    // dimension. These are essential for batch-one convolution models: the
    // fast plan can shard channels over the full mesh instead of wasting one
    // axis on a unit batch dimension. The environment switch remains as an
    // explicit search-space ablation.
    option.allow_mixed_mesh_shape = true;
    if (const char* value =
            std::getenv("XLA_AUTO_SHARDING_ALLOW_MIXED_MESH_SHAPE")) {
      if (value[0] == '1' && value[1] == '\0') {
        option.allow_mixed_mesh_shape = true;
      } else if (!(value[0] == '0' && value[1] == '\0')) {
        LOG(ERROR) << "Invalid XLA_AUTO_SHARDING_ALLOW_MIXED_MESH_SHAPE: "
                   << value << " (expected 0 or 1)";
        return signalPassFailure();
      }
    }
    // Iterative N-D solving can assign successive mesh axes to the same
    // tensor dimension even when mixed-mesh strategies are disabled. GSPMD
    // cannot efficiently reshard those flattened parameter layouts inside a
    // rematerialized loop, so use the direct N-D strategy space by default.
    option.solve_nd_sharding_iteratively = false;
    if (const char* value =
            std::getenv("XLA_AUTO_SHARDING_SOLVE_ND_ITERATIVELY")) {
      if (value[0] == '1' && value[1] == '\0') {
        option.solve_nd_sharding_iteratively = true;
      } else if (!(value[0] == '0' && value[1] == '\0')) {
        LOG(ERROR) << "Invalid XLA_AUTO_SHARDING_SOLVE_ND_ITERATIVELY: "
                   << value << " (expected 0 or 1)";
        return signalPassFailure();
      }
    }
    // Partially replicated dot strategies can require GSPMD to materialize a
    // full parameter before repartitioning it. Disable those recompute-heavy
    // alternatives by default until the Shardy partitioner handles that
    // transition; retain the original search space as an ablation.
    option.allow_recompute_heavy_op = false;
    if (const char* value =
            std::getenv("XLA_AUTO_SHARDING_ALLOW_RECOMPUTE_HEAVY_OP")) {
      if (value[0] == '1' && value[1] == '\0') {
        option.allow_recompute_heavy_op = true;
      } else if (!(value[0] == '0' && value[1] == '\0')) {
        LOG(ERROR) << "Invalid XLA_AUTO_SHARDING_ALLOW_RECOMPUTE_HEAVY_OP: "
                   << value << " (expected 0 or 1)";
        return signalPassFailure();
      }
    }
    // Reference annotations seed a coherent propagation incumbent, but entry
    // input and output layouts are also executable ABI constraints. Preserve
    // those boundary shardings so the solver can only change an internal
    // layout by selecting and paying for an explicit reshard. Intermediate
    // annotations remain removable and therefore do not force a manual plan.
    if (const char* value = std::getenv(
            "XLA_AUTO_SHARDING_REFERENCE_INPUT_CANDIDATE")) {
      if (value[0] == '1' && value[1] == '\0') {
        option.preserve_shardings = AutoShardingOption::PreserveShardingsType::
            kKeepInputOutputShardings;
      } else if (!(value[0] == '0' && value[1] == '\0')) {
        LOG(ERROR)
            << "Invalid XLA_AUTO_SHARDING_REFERENCE_INPUT_CANDIDATE: "
            << value << " (expected 0 or 1)";
        return signalPassFailure();
      }
    }
    option.replace_sharding_with_copy = false;
    // TODO(hanruobing): Add an option to control whether to keep the original
    // sharding or not. The current behavior is to keep the original sharding.
    // TODO(b/424109294): Figure out whether we need to pass backend-specific
    // AliasInfo here.
    AliasInfo alias_info;
    const absl::StatusOr<bool> auto_sharding_status =
        AutoSharding(option, &alias_info).Run(hlo_module.get());
    if (!auto_sharding_status.ok()) {
      LOG(ERROR) << "AutoSharding failed: " << auto_sharding_status.status();
      return signalPassFailure();
    }

    DeviceMesh device_mesh(device_mesh_shape);
    if (sdy_mesh.getDeviceIds().empty()) {
      device_mesh.FillIota(0);
    } else {
      device_mesh.SetValues(sdy_mesh.getDeviceIds());
    }
    if (absl::Status status =
            CanonicalizeHloShardingsForShardy(hlo_module.get(), device_mesh);
        !status.ok()) {
      LOG(ERROR) << status;
      return signalPassFailure();
    }

    // HLO -> Shardy
    absl::StatusOr<mlir::OwningOpRef<ModuleOp>>
        shardy_stablehlo_module_or_status =
            ConvertHloToShardyStablehlo(*hlo_module, module_op.getContext());
    if (!shardy_stablehlo_module_or_status.ok()) {
      LOG(ERROR) << "HLO to Shardy conversion failed: "
                 << shardy_stablehlo_module_or_status.status();
      return signalPassFailure();
    }

    // Replace to the AutoSharding transformed module.
    module_op.getBodyRegion().takeBody(
        shardy_stablehlo_module_or_status.value().get().getBodyRegion());
    // Re-insert the mesh to keep the axes name consistent.
    mlir::SymbolTable symbol_table(module_op);
    mlir::OpBuilder builder(context);

    auto original_mesh_op =
        sdy::MeshOp::create(builder, module_op.getLoc(), "mesh", sdy_mesh);
    symbol_table.insert(original_mesh_op, module_op.getBody()->begin());
    mlir::PassManager dedup_pm(context);
    dedup_pm.addPass(xla::sdy::createSdyRoundTripDedupMeshesPass());
    if (mlir::failed(dedup_pm.run(module_op))) {
      return signalPassFailure();
    }
  }

  StringRef getArgument() const override {
    return "auto-sharding-automatic-partition";
  }

  StringRef getDescription() const override {
    return "Invokes AutoSharding on the module.";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    RegisterDialectDependencies(registry);
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> CreateAutoShardingWrapperPass() {
  return std::make_unique<AutoShardingWrapperPass>();
}

void AddAutoShardingToPipeline(mlir::OpPassManager& pm) {
  pm.addPass(CreateAutoShardingWrapperPass());
}

void RegisterAutoSharding() {
  sdy::AutoPartitionerRegistry::setCallback(&AddAutoShardingToPipeline);
}

void RegisterAutoShardingIfRegistryEmpty() {
  if (!sdy::AutoPartitionerRegistry::isRegistered()) {
    RegisterAutoSharding();
  }
}

}  // namespace spmd
}  // namespace xla

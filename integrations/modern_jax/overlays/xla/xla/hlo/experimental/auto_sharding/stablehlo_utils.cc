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

#include "xla/hlo/experimental/auto_sharding/stablehlo_utils.h"

#include <memory>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/translate/stablehlo.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/service/spmd/shardy/stablehlo_round_trip/stablehlo_export.h"
#include "xla/service/spmd/shardy/stablehlo_round_trip/stablehlo_import.h"

namespace xla::spmd {

absl::StatusOr<std::unique_ptr<xla::HloModule>> ConvertShardyToHlo(
    mlir::ModuleOp shardy_stablehlo_module) {
  mlir::OwningOpRef<mlir::ModuleOp> shardy_stablehlo_module_copy(
      shardy_stablehlo_module.clone());
  mlir::PassManager pm(shardy_stablehlo_module_copy->getContext());

  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::sdy::createSinkDataFlowEdgesPass());
  // TODO(hanruobing): This export pipeline replaces any sdy.sharding_constraint
  // with an mhlo.copy rather than a stablehlo.custom_call @Sharding, we may
  // need to add an option to to convert to custom call @Sharding.
  xla::sdy::StablehloExportPipelineOptions options;
  options.keepHloShardingConstraints = true;
  xla::sdy::addStablehloExportPipeline(pm, options);

  mlir::BaseScopedDiagnosticHandler diagnostic_handler(
      shardy_stablehlo_module_copy->getContext());
  if (!mlir::succeeded(pm.run(shardy_stablehlo_module_copy.get()))) {
    const absl::Status status = diagnostic_handler.ConsumeStatus();
    return absl::InternalError(
        absl::StrCat("Shardy export for HLO failed;\n", status.message()));
  }
  return xla::ConvertStablehloToHlo(shardy_stablehlo_module_copy.get());
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> ConvertHloToShardyStablehlo(
    const xla::HloModule& hlo_module, mlir::MLIRContext* context) {
  auto stablehlo_module_or_status =
      xla::ConvertHloToStablehlo(*context, &hlo_module);
  if (!stablehlo_module_or_status.ok()) {
    return absl::InternalError(absl::StrCat(
        "HLO to StableHLO conversion failed;\n",
        stablehlo_module_or_status.status().message()));
  }
  auto stablehlo_module = std::move(stablehlo_module_or_status).value();

  mlir::BaseScopedDiagnosticHandler diagnostic_handler(context);
  if (mlir::failed(mlir::verify(stablehlo_module.get()))) {
    const absl::Status status = diagnostic_handler.ConsumeStatus();
    return absl::InternalError(absl::StrCat(
        "Failed to verify transformed StableHLO module;\n", status.message()));
  }
  mlir::PassManager pm(context);
  llvm::SmallVector<bool> prop_args = {false};
  llvm::SmallVector<bool> prop_results = {false};
  // This module already carries a complete solver-selected plan. Reopening
  // loop-invariant captures lets propagation replace sharded weights with
  // replicated captures, which inserts large, unmodeled all-gathers before a
  // decode loop. Keep those capture shardings closed for this fixed-plan path.
  xla::sdy::addStablehloImportPipeline(
      pm, prop_args, prop_results, /*enableHloShardingV3=*/false,
      /*openWhileFreeVarsSharding=*/false);
  // TODO(hanruobing): Explore reinserting the original mesh and calling
  // xla::sdy::createDedupMeshesPass
  // StableHLO canonicalization hoists loop-invariant HLO while tuple values
  // into region captures. The imported tuple sharding still contains one
  // entry per pre-canonicalization value, so defer verification until those
  // stale capture entries have been removed below.
  pm.enableVerifier(false);
  if (mlir::failed(pm.run(stablehlo_module.get()))) {
    const absl::Status status = diagnostic_handler.ConsumeStatus();
    return absl::InternalError(absl::StrCat(
        "Failed to convert StableHLO to Shardy dialect;\n", status.message()));
  }
  stablehlo_module->walk([&](mlir::Operation* op) {
    mlir::ArrayRef<mlir::sdy::TensorShardingAttr> shardings =
        mlir::sdy::getShardings(op);
    const unsigned result_count = op->getNumResults();
    if (shardings.size() > result_count &&
        op->getName().getStringRef() == "stablehlo.while") {
      // Canonicalization preserves the prefix order of the loop-carried
      // values and removes only passthrough free variables from the suffix.
      mlir::sdy::setShardings(op, shardings.take_front(result_count));
    } else if (shardings.size() == 1 && result_count > 1 &&
               op->getName().getStringRef() ==
                   "stablehlo.optimization_barrier") {
      // HLO permits one non-tuple sharding on an optimization barrier whose
      // operand is a tuple. StableHLO flattens that tuple into variadic
      // results, so the one sharding applies to every flattened leaf.
      const mlir::sdy::TensorShardingAttr tuple_sharding = shardings.front();
      const bool is_closed = tuple_sharding.getDimShardings().empty()
                                 ? false
                                 : tuple_sharding.getDimShardings()
                                       .front()
                                       .getIsClosed();
      llvm::SmallVector<mlir::sdy::TensorShardingAttr> expanded_shardings;
      expanded_shardings.reserve(result_count);
      for (auto [operand, result_type] :
           llvm::zip(op->getOperands(), op->getResultTypes())) {
        // An optimization barrier is an identity. Preserve the solver-selected
        // sharding already attached to each input leaf; copying the tuple-level
        // fallback to every result would introduce full parameter replication
        // and a large unmodeled SPMD resharding temporary.
        if (mlir::sdy::TensorShardingAttr operand_sharding =
                mlir::sdy::getSharding(operand)) {
          expanded_shardings.push_back(operand_sharding);
        } else {
          expanded_shardings.push_back(
              mlir::sdy::TensorShardingAttr::getFullyReplicated(
                  op->getContext(), mlir::sdy::getTensorRank(result_type),
                  tuple_sharding.getMeshOrRef(), is_closed));
        }
      }
      mlir::sdy::setShardings(op, expanded_shardings);
    }
  });
  if (mlir::failed(mlir::verify(stablehlo_module.get()))) {
    const absl::Status status = diagnostic_handler.ConsumeStatus();
    return absl::InternalError(absl::StrCat(
        "Failed to verify repaired Shardy module;\n", status.message()));
  }
  return stablehlo_module;
}
}  // namespace xla::spmd

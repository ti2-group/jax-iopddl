# Wheel changes and optimization contract

## Ara review

| Decision | Change | Evidence and scope |
|---|---|---|
| Keep | Guard the deduction in XLA's rematerialization tracker | A producer may have a dead output and a live output. CountFreedMemory already deducted the dead one. Test IsCurrentlyLive before clearing the user count, then retain all user-list, buffer and remapping updates. This matches candidate scoring. |
| Keep | Node lifetimes, resolved donation aliases, time costs and forbidden pairs | These encode the original resource and compatibility constraints. A converted or communicated tensor may take time even when there is no edge memory charge. |
| Remove | Blanket extension of entry parameters | Pinned HloLiveRange already starts parameters at computation entry and keeps read-only entry values to schedule end. Respect alias normalization and the existing union of resolved donation intervals. The two-A6000 SFT export is byte-identical with and without the override. |
| Fix | Single-array donation in restored XLA | A direct array result has an empty output shape index. Resolve it to the root and use GetSubStrategyGroup for both sides. The previous tuple-only lookup aborted before the solver. Flat tuple results still select their indexed leaf. |
| Adapt | Repeated-role crosscuts | Optional equality stars, disabled by default. Generate from the current untied graph and pre-sharding HLO. Preserve all occurrence prices, intervals and usages. |
| Exclude | Native binary guard, alternate solvers and workload heuristics | No binary editing, auxiliary edge-memory nodes, segment tree, replicated-weight or layout surcharges, FP32/BF16 gap extensions, workspace reserve, backward gather guard, objective cutoffs, incumbent filters or forced latency-hiding scheduler. No new warm starts. |

The portable [patch](../integrations/modern_jax/live-outputs.patch) includes a scheduled HLO regression. A two-output fusion loses its first output before recomputation. Later a 1,024-element input and 4,096-element concatenation must coexist, plus the single-element output. With four bytes per float the peak must be 20,484 bytes. The unpatched tracker reports 16,388 bytes. The guard affects the compiler after strategy selection. It cannot change a solver prediction on a fixed graph or account in advance for post-SPMD fusion, asynchronous overlap, rematerialization, autotuning, packing and allocator overhead.

## Shared model

Use the [contest definition](https://github.com/asplos-contest/2025/blob/main/IOPDDL.md). Choose one index sᵢ in each node's ordered domain. Minimize

    sum_i c_i(s_i) + sum_(i,j) r_ij(s_i,s_j)

subject to every chosen unary and pair entry being finite and, at every time t,

    sum_{i: start_i <= t < end_i} m_i(s_i) <= B.

Empty intervals consume nothing. Costs are integers (nanoseconds when calibrated), m and B are bytes per device. The bridge treats 10^18 as forbidden, maps it to XLA's infinity sentinel for the built-in solver and uses row-major tables. It converts inclusive XLA interval ends to exclusive ends. The integer cost conversion truncates the sum of compute and communication and shifts negative edge minima before conversion. Built-in CP-SAT takes the same converted coefficients in a copy of the request while retaining native follower variables and the original diagnostic breakdown. Changing fractional coefficients can change the optimizer's choice. MIP scaling, solve tolerances, backend version, search order, parallel scheduling and timeouts can still affect returned assignments. Compare exact sums from the returned node choices, not intermediate solver progress values. Check the actual executable peak separately.

The JSON envelope adds names, opcodes, ordered layouts, original price components, follower indices and optional initialization to the solver tables. A follower or crosscut from a to b adds sₐ = sᵦ. The binary table is 0 for equal indices and 10^18 otherwise. It adds no bytes. XLA flattens follower chains into a star, which may redirect an existing equality to the same component's new root. External IOPDDL receives ordinary edges. CP-SAT shares one Boolean selection vector and accumulates each occurrence's coefficients. A forbidden alias pair using the same Boolean twice must constrain 2x ≤ 1. Returned strategies are checked against the integer graph. Equivalence concerns the chosen tied or untied problem. Ties restrict feasibility and can lose the untied optimum even in exact mode.

## Crosscuts

For the Python optimizer use `io.Optimizer(mesh=(2,), crosscuts="exact")` or `optimizer.replace(crosscuts="relaxed")`. False disables crosscuts, True selects exact, and "combined" selects relaxed matching with period one. The optimizer generates links before solving. IOPDDL can apply fused INT8 repricing before matching. It regenerates links during refinement. It recognizes numeric layer or block identifiers such as model_layers_0_kernel and blocks_2_weight in HLO parameter names. The default distinction by parity mirrors the alternating attention types on Ara. Unnamed, single-choice or ambiguous roles can yield no links. Inspect `plan.crosscut_count` or set dump_dir to retain crosscuts.json and problem-crosscuts.json alongside the original export. An incompatible optional initial assignment is discarded. The selected strategies are checked against the new ties and XLA checks the original graph.

For IOPDDL, automatic matching adds equality edges to the exported graph. For CP-SAT, export applies the links to the native XLA request. The file interface also supports direct XLA calls. Select either automatic matching or a fixed `crosscut_file`.

### Fixed links for direct XLA use

Save the unmodified problem.json and the matching *before_auto_spmd_sharding.txt dump from one untied compile. For direct JAX use XLA_IOPDDL_DUMP_DIR and XLA_FLAGS with --xla_dump_to and --xla_dump_hlo_as_text. Use a fresh dump directory for each compile.

```bash
jax-iopddl-crosscuts untied/problem.json untied/xla_dump/*before_auto_spmd_sharding.txt exact.links --mode exact
export XLA_AUTO_SHARDING_CROSSCUT_FILE="$PWD/exact.links"
# Run the same workload in a new process with a new dump directory.
unset XLA_AUTO_SHARDING_CROSSCUT_FILE
```

For isolated API compilation pass `crosscut_file="exact.links"` to Optimizer or its replace method. The default is untied. Use a fixed calibration and refine="never" when replaying. Changing the calibration, graph, memory budget or domain order can invalidate the file. The first line is the complete untied compiler export, followed by a count and pairs of zero-based leader IDs. XLA checks the entire export byte for byte before applying any links. The file contains model metadata and prices. Keep it with the original artifacts. Use the shared sparse node-cost file before backend selection for matched INT8 comparisons. A downstream repricing wrapper changes prices after crosscut matching.

The CLI follows Ara's parameter and weight-linked dot anchors through unambiguous operand paths. It skips ambiguous layer assignments, tuple and loop boundaries, constants, high fan-out destinations and ambiguous ordered domains. Match the opcode, shape, phase, frame, attributes and ordered input and output layouts after normalizing source numbers. By default the layer pattern captures a number in model_layers_N_ and the layer period is two. Supply --layer-pattern with one numeric capture for another naming scheme. Exact also requires equal unary costs and incident tables aligned by direction, peer opcode and peer strategies. Relaxed drops price equality. Use --mode relaxed --period 1 for across-parity matching. The Python functions jax_iopddl.crosscuts.match and write_crosscuts also accept user-defined roles and generated stars respectively. On the original Ara eight-V100 training export all 13,179 exact and 13,229 relaxed pairs match the archived lists. Relaxed period 1 produces 13,521 links. Regenerate per mesh. Never reuse historical operator indices.

## Source inventory

* [IOPDDL c069b71](https://github.com/ti2-group/iopddl_experiments/tree/c069b7180dd5f48bfeffa002fad865eec86bb115/solver) supplies search and the complete unmodified ToulBar2 tree. Local main.cpp reads and validates optional initial strategies, publishes atomic schema-v2 solution files and records settings, elapsed time and the first publication of the final score. The CMake and Python packaging add tests, static Linux linking and wheel entry points. No new solver algorithm or timeout patch is bundled.
* [OpenXLA 2a49e30](https://github.com/openxla/xla/tree/2a49e3029d1ba3a270103566809c9801107e2441) supplies the compiler. Restore the removed [1975d22 auto-sharding tree](https://github.com/openxla/xla/tree/1975d22b488a0c4c68f4c65463a5f12591d79505/xla/hlo/experimental/auto_sharding) first. The overlay reconnects CPU/GPU and StableHLO passes, Shardy loop captures, tuple handling, physical mesh factorization, supported strategy enumeration, alias handling and reference layouts. The SPMD partitioner decomposes certain partially replicated transitions into gather or local slice plus all-to-all.
* The cost model adds measured mesh and collective prices, kernel throughput and bandwidth, execution counts, conversion and materialization time, flattened gathers, static-slice resharding, dot and convolution work, and INT8 price imports. Existing optional cost scales, fusion and rematerialization discounts, dominated-strategy pruning, propagation hints and validated replay remain configurable. Keep nondefault modeling options identical across comparisons. Removed edge memory stays absent even with legacy JSON. Upstream proto fields remain for compatibility.
* The bridge adds solver dispatch, dumps, validated replay, error handling, worker and clock options. CP-SAT uses SAT and checked parameter and result statuses. The OR-Tools 9.12 patch emits parseable text protobufs. The native runner in the matching jaxlib wheel supports seeded CPU solves and incumbent checkpoints over one continuous search.
* [JAX a25d587](https://github.com/jax-ml/jax/tree/a25d587e56fadc2025408c233776eb359e8f35b7) forwards auto-SPMD build options and supports the isolated Python compiler request. The API supplies automatic topology-aware calibration, caching, optional refinement and reporting. CUDA compatibility includes cuSOLVER feature guards, CCCL, CUPTI and runtime build adjustments, an NCCL runtime version check before native all-to-all and C++ tuple forwarding compatibility.

The exact sources are in integrations/modern_jax/overlays. To audit a prepared tree run git diff HEAD in the JAX checkout and git diff in XLA (the restore is staged), then inspect untracked overlay files in both. The preparation script applies the tracker patch separately. Cached inputs include both the patch and snapshots.


## Regression checks

Run the following from the wheel checkout after installing into a fresh environment. The first three commands run on CPU. The last four need two GPUs.

```bash
python tests/test_api.py
python tests/test_solver_protocol.py "$(command -v iopddl)" tests/data
python tests/test_crosscuts.py "$(command -v iopddl)"
python tests/check_builtin_cpsat.py
python tests/check_crosscuts.py "$(command -v iopddl)"
python tests/check_donation.py
python tests/check_optimizer_crosscuts.py
```

The native test is RecomputeAndCompressHloRematerializationTest.RematTupleDoesNotReleaseDeadOutputTwice in //xla/hlo/transforms/simplifiers:hlo_rematerialization_test. When running it from JAX as an external target, use the GoogleTest status-macro patch listed in XLA's MODULE.bazel. Bazel ignores dependency module overrides. In the local verification, a private copy of JAX's resolved GoogleTest 1.17.0 with that patch was supplied through --override_repository=googletest+=PATH. The test-only override is unnecessary for wheel compilation.


## Saved CUDA targets

The calibration file stores the target as JSON. The Python bridge converts it
to XLA's protobuf text at compile time. When updating the pinned XLA target
schema, regenerate the installed descriptor from the prepared source tree and
the protobuf include directory:

```bash
protoc -I "$XLA_SOURCE" -I "$PROTOBUF_INCLUDE" --include_imports \
  --descriptor_set_out=jax_iopddl/cuda_target.desc \
  xla/stream_executor/device_description.proto
```

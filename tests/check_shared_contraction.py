"""Offline Shardy regression on a 2x4 CUDA target. Run with a V100 SFT profile."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def compile_projection(profile, enabled, directory, case):
    import jax
    import jax.numpy as jnp
    from jax._src.lib import _jax
    from jax_iopddl import Assignment, CostModel, Optimizer, _compiler
    from jax_iopddl.staged import graph_digest, validate_assignment

    def project(x, weight, adapter):
        return x @ weight.T, x @ adapter

    def vocab(x, weight, grad):
        table = weight.T
        return x @ table, jax.lax.dot_general(grad, table, (((2,), (1,)), ((), ())))

    if case != "activation":
        project = vocab
    args = [
        jax.ShapeDtypeStruct(s, jnp.bfloat16)
        for s in [(2, 128, 512), (4096, 512),
                  (2, 128, 4096) if case != "activation" else (512, 16)]
    ]
    config = CostModel.load(profile).profile
    prices = config["compiler_prices"]
    prices.pop("XLA_AUTO_SHARDING_PIN_CONTRACTION_INPUTS", None)
    prices["XLA_AUTO_SHARDING_PRESERVE_SHARED_K"] = int(enabled)
    cm = CostModel.from_profile(config)
    opt = Optimizer(cost_model=cm, memory_budget=14 << 30,
                    crosscuts=False, refine="never")
    exported = opt.export(project, *args)
    doc = json.loads(exported.graph)
    ref = doc["reference_plan"]
    assert ref["opcodes"] == [
        "parameter", "transpose", "parameter", "dot", "parameter", "dot",
        "tuple", "tuple",
    ]

    def index(node, tiles):
        return next(i for i, s in enumerate(ref["strategy_names"][node]) if tiles in s)

    if case != "activation":
        # The forward dot splits the hidden axis, the backward dot splits
        # vocabulary. Both consume the same transpose, as in SFT seed 2.
        def reduction(node, lhs, rhs):
            for i, desc in enumerate(ref["strategy_input_shardings"][node]):
                left, sep, right = desc.partition("src=1:")
                if sep and "allreduce" in left and lhs in left and rhs in right:
                    return i
            raise AssertionError(f"Missing contraction for {node}, {lhs}, {rhs}")

        backward = reduction(5, "[2,1,4]", "[1,4,2]")
        if case == "replicated":
            # Seed 6 already owns the full forward table. The constraint
            # on its backward use must not introduce a gather for forward.
            x = (index(0, "replicated"), index(1, "replicated"), 0,
                 index(3, "[2,4,1]"), index(4, "[2,4,1]"), backward,
                 index(6, "[2,4,1]"), index(7, "[2,1,1,4]"))
        else:
            x = (index(0, "[4,1,2]"), index(1, "[1,4,2]"), 0,
                 reduction(3, "[1,1,4,2]", "[4,1,2]"), index(4, "[2,1,4]"),
                 backward, index(6, "replicated"), index(7, "[2,1,1,4]"))
    else:
        # The adapter wants the activation tiled by batch and sequence. The
        # large projection requires a distinct use tiled by sequence and K.
        wide = next(
            i for i, s in enumerate(ref["strategy_input_shardings"][3])
            if "allreduce" in s and "[1,4,2]" in s and "[2,1,4]" in s
        )
        weight = index(0, "[1,8]")
        x = (weight, weight, index(2, "[2,4,1]"), wide, 0,
             index(5, "[2,4,1]"), index(6, "[1,4,1,2]"), index(7, "[2,4,1]"))
    plan = Assignment(x, graph_digest(exported.graph),
                      *validate_assignment(doc["problem"], x), exported.mesh,
                      exported.crosscuts, exported.objective_offset)
    plan.save(directory / "assignment.json")
    opt._live_mesh = opt._mesh(cm.target.offline_devices())

    class Complete(Exception):
        pass

    def capture(request, backend, module, devices, options, callbacks):
        assert not callbacks
        os.environ.update(json.loads(request))
        opts = _compiler._allocator_options(options, cm.target.allocator_bytes)
        backend.compile(module, executable_devices=_jax.DeviceList(tuple(devices)),
                        compile_options=opts)
        raise Complete

    _compiler.compile_isolated = capture
    try:
        opt.replay(project, *args, assignment=plan)
    except Complete:
        return
    raise AssertionError("Expected an offline replay")


def verify(profile, case):
    # XLA parses dump flags once per process.
    with tempfile.TemporaryDirectory() as root:
        dumps = []
        assignments = []
        for enabled in (0, 1):
            path = Path(root) / str(enabled)
            path.mkdir()
            env = dict(os.environ, JAX_PLATFORMS="cpu",
                       XLA_FLAGS=f"--xla_dump_to={path} --xla_dump_hlo_as_text")
            subprocess.run([sys.executable, "-B", __file__, profile,
                            str(enabled), str(path), case], env=env, check=True)
            assignments.append(json.loads((path / "assignment.json").read_bytes()))
            (hlo,) = path.glob("*after_spmd_partitioner.txt")
            dumps.append(hlo.read_text())
        assert assignments[0] == assignments[1]
        old, fixed = dumps
        if case != "activation":
            full = "bf16[512,4096]{0,1} all-gather("
            assert full not in fixed
            if case == "weight":
                assert full in old
                assert "bf16[2,128,4096]{2,1,0} all-reduce(" in fixed
            assert "bf16[1,128,512]{2,1,0} all-reduce(" in fixed
            print(f"Verified identical assignment and expected layouts ({case})")
            return
        full = "bf16[512,4096]{1,0} all-gather("
        assert full in old and full not in fixed
        assert "bf16[2,32,4096]{2,1,0} all-reduce(" in fixed
        for hlo in dumps:
            assert "bf16[1,32,16]{2,1,0} dot(" in hlo
        print("Verified identical assignment, restored K reduction and unchanged adapter")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        for case in ("activation", "weight", "replicated"):
            verify(sys.argv[1], case)
    else:
        compile_projection(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])

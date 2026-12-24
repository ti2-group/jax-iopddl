"""Run each backend in a fresh process on two GPUs, using the installed wheels."""

import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from check_builtin_cpsat import evaluate
from jax_iopddl.crosscuts import match, write_crosscuts


def compile_graph():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    def fn(x, a, b):
        return jnp.tanh(x @ a) + x @ b

    mesh = jax.make_mesh(
        (2,), ("m",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2]
    )
    args = [np.ones(shape, np.float32) for shape in [(32, 256), (256, 512), (256, 512)]]
    x = jax.ShapeDtypeStruct(
        args[0].shape, args[0].dtype, sharding=NamedSharding(mesh, PartitionSpec())
    )
    options = dict(
        use_auto_spmd_partitioning=True,
        auto_spmd_partitioning_mesh_shape=(2,),
        auto_spmd_partitioning_mesh_ids=(0, 1),
    )
    with jax.set_mesh(mesh):
        executable = jax.jit(fn, compiler_options=options).lower(x, *args[1:]).compile()
        placed = [
            jax.device_put(a, s) for a, s in zip(args, executable.input_shardings[0])
        ]
        np.testing.assert_allclose(np.asarray(executable(*placed)), 257.0, rtol=1e-5)


def check(work, solvers):
    env = dict(
        os.environ,
        XLA_AUTO_SHARDING_SOLVER="ortools",
        XLA_AUTO_SHARDING_TIMEOUT_SECONDS="10",
        XLA_AUTO_SHARDING_CPSAT_WALL_TIME="1",
        XLA_AUTO_SHARDING_CPSAT_WORKERS="8",
        XLA_IOPDDL_TIMEOUT_SECONDS="3",
        XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES=str(2**30),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_PLATFORMS="cuda",
        JAX_ENABLE_COMPILATION_CACHE="false",
    )
    env.pop("XLA_AUTO_SHARDING_CROSSCUT_FILE", None)

    def invoke(tag, fail=False):
        directory = work / tag
        directory.mkdir()
        proc = subprocess.run(
            [sys.executable, __file__, "--compile"],
            env=dict(env, XLA_IOPDDL_DUMP_DIR=str(directory)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if fail:
            assert proc.returncode and "matching untied export" in proc.stdout, (
                proc.stdout
            )
            return
        assert proc.returncode == 0, proc.stdout
        return directory / "problem.json"

    original = invoke("untied")
    doc = json.loads(original.read_bytes())
    # Match the two independent weight parameters. Input x is replicated.
    roles = {
        i: (i, "weight")
        for i, op in enumerate(doc["reference_plan"]["opcodes"])
        if op == "parameter" and len(doc["problem"]["nodes"]["costs"][i]) > 1
    }
    links = match(doc, roles, mode="relaxed", period=1)
    assert len(links) == 1, (roles, doc["reference_plan"])
    a, b = links[0]
    path = work / "stars"
    write_crosscuts(original, path, links)
    env["XLA_AUTO_SHARDING_CROSSCUT_FILE"] = str(path)
    expected = None
    for i, solver in enumerate([None, *solvers]):
        if solver:
            env.update(
                XLA_AUTO_SHARDING_SOLVER="iopddl",
                XLA_IOPDDL_SOLVER_PATH=str(Path(solver).resolve()),
            )
        export = invoke(str(i))
        if expected is None:
            expected = export.read_bytes()
        assert export.read_bytes() == expected
        tied = json.loads(expected)
        p = tied["problem"]
        assert p["nodes"] == doc["problem"]["nodes"]
        assert set(p["edges"]) == {"nodes", "costs"}
        assert tied["reference_plan"]["follow"][b] == a
        result = json.loads(export.with_name("solution.json").read_bytes())
        choices = result["strategies"]
        assert choices[a] == choices[b]
        sizes = list(map(len, p["nodes"]["costs"]))
        best = None
        for plan in itertools.product(*map(range, sizes)):
            score = evaluate(doc["problem"], plan) if plan[a] == plan[b] else None
            assert evaluate(p, plan) == score
            if score is not None and (best is None or score[0] < best):
                best = score[0]
        assert evaluate(p, choices) == (best, result["max_usage"])
        assert best == int(result["objective"])
        print(solver or "built-in", links, best, choices)
    path.write_bytes(b"stale\n1\n0 1\n")
    invoke("stale", fail=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--compile"]:
        compile_graph()
    else:
        with tempfile.TemporaryDirectory() as work:
            check(Path(work), sys.argv[1:])

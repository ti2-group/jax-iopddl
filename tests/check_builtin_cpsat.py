"""Run directly with the patched wheels and two GPUs in a fresh process."""

import itertools
import json
import os
from pathlib import Path
import tempfile


def evaluate(problem, choices):
    nodes, edges = problem["nodes"], problem["edges"]
    costs = [row[i] for row, i in zip(nodes["costs"], choices, strict=True)]
    for (u, v), row in zip(edges["nodes"], edges["costs"], strict=True):
        costs.append(row[choices[u] * len(nodes["costs"][v]) + choices[v]])
    if max(costs) >= 10**18:
        return None
    changes = {}
    for (start, end), row, i in zip(
        nodes["intervals"], nodes["usages"], choices, strict=True
    ):
        changes[start] = changes.get(start, 0) + row[i]
        changes[end] = changes.get(end, 0) - row[i]
    peak = max(itertools.accumulate(changes[t] for t in sorted(changes)))
    if peak <= problem["usage_limit"]:
        return sum(costs), peak
    return None


def check(directory):
    os.environ.update(
        XLA_AUTO_SHARDING_SOLVER="ortools",
        XLA_IOPDDL_DUMP_DIR=str(directory),
        XLA_AUTO_SHARDING_TIMEOUT_SECONDS="10",
        XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES=str(2**30),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_PLATFORMS="cuda",
        JAX_ENABLE_COMPILATION_CACHE="false",
    )
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("m",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    args = [np.ones(shape, np.float32) for shape in [(32, 256), (256, 512), (512, 128)]]
    x = jax.ShapeDtypeStruct(args[0].shape, args[0].dtype,
                            sharding=NamedSharding(mesh, PartitionSpec()))
    options = dict(use_auto_spmd_partitioning=True,
                   auto_spmd_partitioning_mesh_shape=(2,),
                   auto_spmd_partitioning_mesh_ids=(0, 1))

    def fn(x, w, b):
        return jnp.tanh(x @ w) @ b

    with jax.set_mesh(mesh):
        executable = jax.jit(fn, compiler_options=options).lower(x, *args[1:]).compile()
        placed = [jax.device_put(a, s) for a, s in zip(args, executable.input_shardings[0])]
        np.testing.assert_allclose(np.asarray(executable(*placed)), 512., rtol=1e-5)

    problem = json.loads((directory / "problem.json").read_text())["problem"]
    result = json.loads((directory / "solution.json").read_text())
    assert result["backend"] == "ortools-cpsat" and result["proven_optimal"], result
    sizes = [len(row) for row in problem["nodes"]["costs"]]
    assert len(sizes) == 6, sizes
    scores = [score[0] for plan in itertools.product(*map(range, sizes))
              if (score := evaluate(problem, plan)) is not None]
    actual = evaluate(problem, result["strategies"])
    assert actual == (int(result["objective"]), int(result["max_usage"])), result
    assert actual[0] == min(scores), (actual, min(scores))
    print("Validated optimum", actual, result["strategies"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))

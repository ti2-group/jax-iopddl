"""Exercise the empty root shape index for a donated single array on two GPUs."""

import os
import tempfile
from pathlib import Path


def check(out):
    os.environ.update(
        XLA_AUTO_SHARDING_SOLVER="ortools",
        XLA_AUTO_SHARDING_CPSAT_WORKERS="8",
        XLA_AUTO_SHARDING_CPSAT_WALL_TIME="1",
        XLA_AUTO_SHARDING_TIMEOUT_SECONDS="10",
        XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES=str(2**30),
        XLA_IOPDDL_DUMP_DIR=str(out),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_PLATFORMS="cuda",
        JAX_ENABLE_COMPILATION_CACHE="false",
    )
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh(
        (2,), ("m",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2]
    )
    args = [np.ones(shape, np.float32) for shape in [(32, 256), (256, 256), (256, 256)]]
    x = jax.ShapeDtypeStruct(
        args[0].shape, args[0].dtype, sharding=NamedSharding(mesh, PartitionSpec())
    )
    options = dict(
        use_auto_spmd_partitioning=True,
        auto_spmd_partitioning_mesh_shape=(2,),
        auto_spmd_partitioning_mesh_ids=(0, 1),
    )

    def fn(x, w, b):
        return jnp.tanh(x @ w) @ b

    with jax.set_mesh(mesh):
        exe = (
            jax.jit(
                fn,
                donate_argnums=(0,),
                out_shardings=NamedSharding(mesh, PartitionSpec()),
                compiler_options=options,
            )
            .lower(x, *args[1:])
            .compile()
        )
        inputs = [jax.device_put(a, s) for a, s in zip(args, exe.input_shardings[0])]
        np.testing.assert_allclose(np.asarray(exe(*inputs)), 256.0)
        print(exe.memory_analysis())
        assert exe.memory_analysis().alias_size_in_bytes == args[0].nbytes


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))

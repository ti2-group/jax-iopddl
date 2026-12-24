"""Per-compilation PJRT bridge for the pinned JAX build."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def compile_isolated(request, backend, module, devices, options, callbacks):
    if callbacks:
        raise ValueError("IOPDDL isolated compilation cannot serialize host callbacks")
    from jax._src.interpreters import mlir

    # XLA reads its calibration tables once per process. Send only compiler
    # inputs to a fresh process, never model weights or Python callables.
    environment = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("XLA_AUTO_SHARDING_", "XLA_IOPDDL_"))
    }
    environment.update(json.loads(request))
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if "IOPDDL_INT8_SOLVER" in environment or "IOPDDL_CROSSCUT_MODE" in environment:
        # The StableHLO auto-sharding pass creates a second HLO module using
        # process defaults, before the executable's DebugOptions apply.
        dump = Path(environment["XLA_IOPDDL_DUMP_DIR"]) / "xla_dump"
        environment["XLA_FLAGS"] = (
            environment.get("XLA_FLAGS", "")
            + f' --xla_dump_to="{dump}" --xla_dump_hlo_as_text'
        ).strip()
    with tempfile.TemporaryDirectory(prefix="jax-iopddl-") as work:
        path = Path(work)
        (path / "module").write_bytes(mlir.module_to_bytecode(module))
        (path / "options").write_bytes(options.SerializeAsString())
        subprocess.run(
            [
                sys.executable,
                "-m",
                "jax_iopddl._compiler",
                work,
                *(str(d.id) for d in devices),
            ],
            env=environment,
            check=True,
        )
        return backend.deserialize_executable(
            (path / "exe").read_bytes(), devices, options
        )


def main():
    import jax
    from jax._src.lib import xla_client as xc

    path = Path(sys.argv[1])
    options = xc.CompileOptions.ParseFromString((path / "options").read_bytes())
    if "IOPDDL_INT8_SOLVER" in os.environ or "IOPDDL_CROSSCUT_MODE" in os.environ:
        dumps = Path(os.environ["XLA_IOPDDL_DUMP_DIR"]) / "xla_dump"
        debug = options.executable_build_options.debug_options
        debug.xla_dump_to = str(dumps)
        debug.xla_dump_hlo_as_text = True
    devices = {d.id: d for d in jax.devices("gpu")}
    selected = [devices[int(i)] for i in sys.argv[2:]]
    client = selected[0].client
    exe = client.compile_and_load((path / "module").read_bytes(), selected, options)
    (path / "exe").write_bytes(client.serialize_executable(exe))


if __name__ == "__main__":
    main()

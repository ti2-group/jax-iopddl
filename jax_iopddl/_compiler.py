"""Per-compilation PJRT bridge for the pinned JAX build."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


class RequestExported(Exception):
    """Stop the JAX compilation when the compiler has exported its graph."""


def _varint(number):
    data = bytearray()
    while number >= 128:
        data.append((number & 127) | 128)
        number >>= 7
    return bytes(data) + bytes([number])


def _allocator_options(options, memory):
    # CompileOptionsProto field 3 is ExecutableBuildOptionsProto. Its field
    # 15 is device_memory_size in the pinned XLA revision.
    record = _varint(15 << 3) + _varint(memory)
    suffix = _varint((3 << 3) | 2) + _varint(len(record)) + record
    return type(options).ParseFromString(options.SerializeAsString() + suffix)


def _dump_hlo(env):
    return any(key in env for key in ("IOPDDL_INT8_SOLVER", "IOPDDL_CROSSCUT_MODE", "IOPDDL_EXPORT_HLO"))


def compile_isolated(request, backend, module, devices, options, callbacks):
    if callbacks:
        raise ValueError("IOPDDL isolated compilation cannot serialize host callbacks")
    from jax._src.interpreters import mlir

    # XLA reads its calibration tables once per process. Send only compiler
    # inputs to a fresh process, never model weights or Python callables.
    environment = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("XLA_AUTO_SHARDING_", "XLA_IOPDDL_", "IOPDDL_"))
    }
    environment.update(json.loads(request))
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if _dump_hlo(environment):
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
                "-P",
                "-m",
                "jax_iopddl._compiler",
                work,
                *(str(d.id) for d in devices),
            ],
            env=environment,
            check=True,
        )
        if "XLA_IOPDDL_REQUEST_OUT" in environment:
            raise RequestExported
        return backend.deserialize_executable(
            (path / "exe").read_bytes(), devices, options
        )


def main():
    import jax
    from jax._src.lib import _jax, xla_client as xc

    path = Path(sys.argv[1])
    options = xc.CompileOptions.ParseFromString((path / "options").read_bytes())
    if _dump_hlo(os.environ):
        dumps = Path(os.environ["XLA_IOPDDL_DUMP_DIR"]) / "xla_dump"
        debug = options.executable_build_options.debug_options
        debug.xla_dump_to = str(dumps)
        debug.xla_dump_hlo_as_text = True
    module = (path / "module").read_bytes()
    export = os.environ.get("XLA_IOPDDL_REQUEST_OUT")
    target = os.environ.get("IOPDDL_OFFLINE_TARGET")
    if target:
        from .target import CudaTarget

        cuda = CudaTarget(**json.loads(target))
        devices = cuda.offline_devices()
        options = _allocator_options(options, cuda.allocator_bytes)
        from jax._src.interpreters import mlir
        from jax._src.lib.mlir import ir

        try:
            with mlir.make_ir_context():
                computation = ir.Module.parse(module)
                devices[0].client.compile(computation, executable_devices=_jax.DeviceList(tuple(devices)),
                                          compile_options=options)
        except jax.errors.JaxRuntimeError:
            if export and Path(export).is_file() and Path(export + ".json").is_file():
                return
            raise
        raise RuntimeError("The compiler finished without stopping at request export")
    if "IOPDDL_REPLAY_ALLOCATOR_BYTES" in os.environ:
        options = _allocator_options(options, int(os.environ["IOPDDL_REPLAY_ALLOCATOR_BYTES"]))
    devices = {d.id: d for d in jax.devices("gpu")}
    selected = [devices[int(i)] for i in sys.argv[2:]]
    client = selected[0].client
    try:
        exe = client.compile_and_load(module, selected, options)
    except jax.errors.JaxRuntimeError:
        if export and Path(export).is_file() and Path(export + ".json").is_file():
            return
        raise
    if export:
        raise RuntimeError("The compiler finished without stopping at request export")
    (path / "exe").write_bytes(client.serialize_executable(exe))


if __name__ == "__main__":
    main()

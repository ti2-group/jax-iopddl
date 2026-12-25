"""The CUDA compiler target and ordered mesh for offline graph export."""

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


@dataclass(frozen=True)
class CudaTarget:
    """A portable XLA CUDA target and its local device order."""

    mesh: tuple[int, ...]
    config: str | dict
    allocator_bytes: int
    device_kind: str
    device_ids: tuple[int, ...] = ()
    axis_names: tuple[str, ...] = ()

    def __post_init__(self):
        shape = tuple(self.mesh)
        if not shape or any(type(n) is not int or n < 1 for n in shape) or math.prod(shape) < 2:
            raise ValueError("A CUDA target needs a mesh of at least two devices")
        ids = tuple(self.device_ids) or tuple(range(math.prod(shape)))
        if sorted(ids) != list(range(math.prod(shape))):
            raise ValueError("device_ids must order the local devices in the mesh")
        if not self.config or type(self.allocator_bytes) is not int or self.allocator_bytes < 1:
            raise ValueError("A CUDA target needs its XLA configuration and allocator limit")
        from ._target_config import to_text

        object.__setattr__(self, "config", to_text(self.config))
        object.__setattr__(self, "mesh", shape)
        object.__setattr__(self, "device_ids", ids)
        names = tuple(self.axis_names) or tuple(f"axis{i}" for i in range(len(shape)))
        if len(names) != len(shape) or len(set(names)) != len(names):
            raise ValueError("axis_names must uniquely name the mesh dimensions")
        object.__setattr__(self, "axis_names", names)

    def to_profile(self):
        from ._target_config import to_object

        return asdict(self) | {"config": to_object(self.config)}

    @classmethod
    def from_visible_devices(cls, mesh=None):
        """Record XLA's device description without allocating a second memory pool."""
        import jax

        available = jax.local_devices(backend="gpu")
        shape = tuple(mesh) if mesh is not None else (len(available),)
        count = math.prod(shape)
        if count < 2 or len(available) < count:
            raise ValueError(f"Mesh {shape} needs {count} local CUDA devices")
        devices = available[:count]
        if len({device.device_kind for device in devices}) != 1:
            raise ValueError("Offline export requires a homogeneous CUDA mesh")
        allocator = min(device.memory_stats()["bytes_limit"] for device in devices)
        with tempfile.TemporaryDirectory(prefix="iopddl-target-") as work:
            env = dict(os.environ, JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false")
            env["XLA_FLAGS"] = env.get("XLA_FLAGS", "") + f' --xla_dump_to="{work}" --xla_dump_hlo_as_text'
            subprocess.run(
                [sys.executable, "-c",
                 "import jax; jax.jit(lambda x: x + 1).lower(jax.ShapeDtypeStruct((2,), 'float32')).compile()"],
                env=env, check=True,
            )
            target, = Path(work).glob("*.gpu_target_config.pbtxt")
            return cls(shape, target.read_text(), allocator, devices[0].device_kind)

    def offline_devices(self):
        from jax.experimental.topologies import get_topology_desc

        topology = get_topology_desc(platform="cuda", topology=f"1 x 1 x {math.prod(self.mesh)}",
                                     target_config=self.config)
        return [topology.devices[i] for i in self.device_ids]

    def validate_devices(self, devices):
        if len(devices) != math.prod(self.mesh) or any(
            device.device_kind != self.device_kind for device in devices
        ):
            raise ValueError(f"Replay requires {self.mesh} of {self.device_kind}")

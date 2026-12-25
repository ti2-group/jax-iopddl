"""Portable, immutable calibration snapshots and local, topology-aware caches."""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from .cost_model import compiler_environment, load_calibration
from .benchmark_mesh_costs import KINDS
from .target import CudaTarget


class CostModelMismatchError(ValueError):
    """The cost model describes a different machine configuration."""


class CostModelWarning(UserWarning):
    """Calibration is incomplete or an execution disagrees with the prediction."""


def shape_of(mesh):
    shape = tuple(mesh)
    if not shape or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("mesh must contain positive integer dimensions")
    if math.prod(shape) < 2:
        raise ValueError("XLA automatic partitioning requires at least two GPUs")
    return shape


def _runtime_defaults(devices, inventory):
    """Apply the tested legacy-driver defaults before the first NCCL collective."""
    driver = inventory[0].split(",")[-2].strip()
    if driver != "550.54.14" or not all(
        "V100" in d.device_kind or "P100" in d.device_kind for d in devices
    ):
        return {}
    # NCCL initializes process-wide. Preserve explicit application overrides.
    keys = ("NCCL_CUMEM_ENABLE", "NCCL_CUMEM_HOST_ENABLE")
    settings = {key: os.environ.setdefault(key, "0") for key in keys}
    # Scope the CUDA graph workaround to this optimizer's executables.
    if "--xla_gpu_enable_command_buffer" not in os.environ.get("XLA_FLAGS", ""):
        settings["disable_command_buffers"] = True
    return {"legacy_cuda": settings}


def hardware(mesh):
    import jax
    import jaxlib

    devices = jax.local_devices(backend="gpu")
    if len(devices) < math.prod(mesh):
        raise CostModelMismatchError(
            f"mesh {mesh} needs {math.prod(mesh)} GPUs, got {len(devices)}"
        )
    selected = devices[: math.prod(mesh)]

    def query(*args):
        return subprocess.check_output(["nvidia-smi", *args], text=True)

    topo = re.sub(r"\x1b\[[0-9;]*m", "", query("topo", "-m"))
    inventory = query(
        "--query-gpu=index,name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    )
    versions = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name", "").lower().replace("_", "-")
        if name.startswith(("jax-cuda", "nvidia-")):
            versions[name] = dist.version
    return dict(
        **_runtime_defaults(selected, inventory.splitlines()),
        version=1,
        mesh=list(mesh),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        packages=versions,
        platform=selected[0].client.platform_version,
        order=os.getenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST"),
        visible=os.getenv("CUDA_VISIBLE_DEVICES"),
        gpus=[[d.device_kind, str(d.compute_capability), d.id] for d in selected],
        inventory=inventory.splitlines(),
        topology=[line.split() for line in topo.splitlines() if line.startswith("GPU")],
    )


def _path(config, cache_dir):
    base = Path(
        cache_dir
        or os.environ.get(
            "JAX_IOPDDL_CACHE_DIR",
            Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "jax-iopddl",
        )
    )
    return base / (
        hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        + ".json"
    )


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _price_scalar(text):
    try:
        value = json.loads(text)
    except ValueError:
        return text
    return value if type(value) in (int, float, bool) else text


def _decode_price(name, value):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a compiler setting string")
    if name.endswith("_TABLE"):
        return [[_price_scalar(cell) for cell in row.split(",")] for row in value.split(";")]
    if name.endswith(("_ALPHA", "_BETA")):
        return [_price_scalar(cell) for cell in value.split(":")]
    return _price_scalar(value)


def _encode_price(name, value):
    def scalar(item):
        if type(item) is bool:
            return str(item).lower()
        if not isinstance(item, (str, int, float)):
            raise ValueError(f"Invalid value in {name}")
        return str(item)

    if name.endswith("_TABLE") and isinstance(value, list) and all(isinstance(row, list) for row in value):
        return ";".join(",".join(map(scalar, row)) for row in value)
    if name.endswith(("_ALPHA", "_BETA")) and isinstance(value, list):
        return ":".join(map(scalar, value))
    return scalar(value)


@dataclass(frozen=True)
class CostModel:
    """Immutable JSON snapshot. The profile property returns a private copy."""

    _json: str

    @classmethod
    def from_profile(cls, profile):
        profile = dict(profile)
        if profile.get("target"):
            profile["target"] = CudaTarget(**profile["target"]).to_profile()
        if "compiler_prices" in profile and profile.get("schema_version") == 1:
            profile["compiler_prices"] = {
                name: _decode_price(name, value) for name, value in profile["compiler_prices"].items()
            }
            profile["schema_version"] = 2
        model = cls(json.dumps(profile, sort_keys=True, allow_nan=False))
        model.environment()
        return model

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = json.loads(path.read_text())
        if data.get("schema") != "jax-iopddl-compiler-prices":
            data = load_calibration(path)
        return cls.from_profile(data)

    @classmethod
    def from_compiler_prices(cls, target, prices):
        """Keep an archived calibrated compiler price table byte for byte."""
        return cls.from_profile({
            "schema": "jax-iopddl-compiler-prices", "schema_version": 1,
            "mesh_shape": list(target.mesh), "target": target.to_profile(),
            "compiler_prices": dict(prices),
        })

    @property
    def target(self):
        target = self.profile.get("target")
        return CudaTarget(**target) if target else None

    def with_target(self, target):
        if self.mesh != target.mesh:
            raise CostModelMismatchError("CUDA target mesh differs from the calibration mesh")
        return self.from_profile(self.profile | {"target": target.to_profile()})

    @property
    def profile(self):
        return json.loads(self._json)

    @property
    def mesh(self):
        return tuple(self.profile["mesh_shape"])

    def validate(self, config):
        if self.mesh != tuple(config["mesh"]):
            raise CostModelMismatchError(
                f"Calibrated mesh {self.mesh}, requested {tuple(config['mesh'])}"
            )
        saved = self.profile.get("hardware")
        if not saved and self.target is not None:
            if any(row[0] != self.target.device_kind for row in config["gpus"]):
                raise CostModelMismatchError("CUDA device kind differs from the stored target")
            return
        if not saved:
            raise CostModelMismatchError(
                "Missing hardware fingerprint. Recalibrate with io.calibrate()."
            )
        changes = [k for k in config if saved.get(k) != config[k]]
        if changes:
            raise CostModelMismatchError(
                "Incompatible calibration: " + ", ".join(changes)
            )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", delete=False
        ) as tmp:
            tmp.write(self._json + "\n")
        os.replace(tmp.name, path)

    def environment(self):
        data = self.profile
        if "compiler_prices" in data:
            prices = data["compiler_prices"]
            if data.get("schema_version") != 2 or any(
                not name.startswith("XLA_AUTO_SHARDING_")
                or any(word in name for word in ("SOLVER", "WARM_START", "FILE", "BUDGET", "HINT"))
                for name in prices
            ):
                raise ValueError("Invalid archived compiler price settings")
            return {name: _encode_price(name, value) for name, value in prices.items()}
        return compiler_environment(
            data,
            mode="calibrated",
            dot_throughput_model="idw_log_mnk",
            rematerializable_memory_scale=1.0,
            conv_throughput_model="idw_log_conv"
            if data["kernel"].get("conv_samples")
            else "scalar",
        )

    def summary(self):
        p = self.profile
        if "compiler_prices" in p:
            return f"{self.target.device_kind} mesh={self.mesh}, archived compiler prices"
        k = p["kernel"]
        return (
            f"{p.get('hardware', {}).get('gpus', [['unknown']])[0][0]} mesh={self.mesh}, "
            f"{len(k['gemm_samples'])} GEMM samples, {k['memory_bytes_per_second'] / 1e9:.1f} GB/s, "
            f"launch={k.get('device_kernel_launch_nanoseconds', k['launch_nanoseconds']) / 1e3:.2f} µs"
        )

    def __str__(self):
        return self.summary()


def _probe(config, warmup, iterations, timing_batch, collectives):
    shape = config["mesh"]
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    env.pop("XLA_FLAGS", None)
    if config.get("legacy_cuda", {}).get("disable_command_buffers"):
        env["XLA_FLAGS"] = "--xla_gpu_enable_command_buffer="
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "profile.json"
        command = [
            sys.executable,
            str(Path(__file__).with_name("benchmark_mesh_costs.py")),
            "--mesh-shape",
            ",".join(map(str, shape)),
            "--mesh-axis-names",
            ",".join(f"axis{i}" for i in range(len(shape))),
            "--warmups",
            str(warmup),
            "--iterations",
            str(iterations),
            "--kernel-iterations",
            str(iterations),
            "--timing-batch",
            str(timing_batch),
            "--sizes-kib",
            "1,4,16,64,256",
            "--sizes-mib",
            "1,4,16,64",
            "--collectives",
            ",".join(collectives),
            "--output",
            str(path),
        ]
        subprocess.run(command, env=env, stdout=subprocess.DEVNULL, check=True)
        data = load_calibration(path)
        # Shardy may combine all mesh dimensions into a single physical axis.
        if len(shape) > 1:
            flat = Path(work) / "flat.json"
            command[3] = str(math.prod(shape))
            command[5] = "flat"
            command[-1] = str(flat)
            subprocess.run(
                command + ["--kernel-from", str(path)],
                env=env,
                stdout=subprocess.DEVNULL,
                check=True,
            )
            data["postcompiled_collective_axes"] = load_calibration(flat)["axes"]
    data["hardware"] = config
    launch = subprocess.check_output(
        [sys.executable, "-m", "jax_iopddl._launch"], env=env
    )
    data["kernel"].update(json.loads(launch))
    if float(config["gpus"][0][1]) < 8:
        data["kernel"]["bf16_backend_bytes_per_element"] = 4
    return CostModel.from_profile(data).with_target(CudaTarget.from_visible_devices(shape))


def calibrate(
    mesh,
    *,
    cache_dir=None,
    warmup=5,
    iterations=20,
    timing_batch=None,
    collectives=KINDS,
    dtypes=None,
    force=True,
):
    """Explicit calibration refreshes the baseline. Automatic lookup uses force=False."""
    shape = shape_of(mesh)
    counts = (
        (warmup, iterations)
        if timing_batch is None
        else (warmup, iterations, timing_batch)
    )
    if any(type(n) is not int or n < 1 for n in counts):
        raise ValueError(
            "warmup, iterations and timing_batch must be positive integers"
        )
    collectives = tuple(collectives)
    if "all_reduce" not in collectives or set(collectives) - set(KINDS):
        raise ValueError(f"Choose from {KINDS} and include all_reduce")
    if isinstance(dtypes, str):
        dtypes = (dtypes,)
    config = hardware(shape)
    if timing_batch is None:
        # The unrolled 64-collective probe can exhaust NCCL allocations on
        # eight V100s with driver 550.54.14. Keep all timing iterations.
        timing_batch = 2 if "legacy_cuda" in config and math.prod(shape) >= 8 else 64
    path = _path(config, cache_dir)
    with locked(path):
        old = CostModel.load(path) if path.exists() else None
        if old is not None:
            old.validate(config)
            if not force:
                return old
        model = _probe(config, warmup, iterations, timing_batch, collectives)
        from .refinement import key, measure, merge

        if old:
            known = {key(r) for r in model.profile["kernel"]["gemm_samples"]}
            model = merge(
                model,
                [
                    r
                    for r in old.profile["kernel"]["gemm_samples"]
                    if key(r) not in known
                ],
            )
        if dtypes is None:
            dtypes = ("float16",) if float(config["gpus"][0][1]) < 8 else ()
        if dtypes:
            import numpy as np

            shapes = [
                (np.dtype(dt).name, *key(row)[1:])
                for dt in dtypes
                for row in model.profile["kernel"]["gemm_samples"][:12]
            ]
            model = merge(model, measure(shapes, warmup, iterations))
        model.save(path)
        return model

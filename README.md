# JAX IOPDDL

Patched JAX and OpenXLA wheels with the IOPDDL automatic sharding solver.
[Download the preview bundles](https://github.com/ti2-group/jax-iopddl/releases/tag/v0.1.0-rc.3).

## Install on Linux x86-64

Use CPython 3.12 and an NVIDIA driver compatible with your CUDA version.
The solver is built on Ubuntu 24.04 and requires libgomp and a compatible libstdc++.

| Bundle | Compiled targets |
| --- | --- |
| CUDA 12 | P100 (6.0), V100 (7.0), A100 (8.0), RTX A6000 (8.6) |
| CUDA 13 | A100 (8.0), RTX A6000 (8.6) |

Select one bundle in a fresh directory. CUDA 12 pairs cuBLAS 12.8 with cuDNN 9.8 for Pascal and Volta.
Hardware support for individual kernels and data types varies.

```bash
set -e
cuda=12  # or 13
base=https://github.com/ti2-group/jax-iopddl/releases/download/v0.1.0-rc.3
bundle=jax-iopddl-cuda${cuda}-cp312-linux-x86_64
curl -fLSs "$base/$bundle.tar.gz" -o "$bundle.tar.gz"
curl -fLSs "$base/SHA256SUMS" -o SHA256SUMS
grep -F "  $bundle.tar.gz" SHA256SUMS | sha256sum -c -
tar -xzf "$bundle.tar.gz"
cd "$bundle"
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ./*.whl -r requirements.txt
install -m755 iopddl "$VIRTUAL_ENV/bin/iopddl"
export XLA_AUTO_SHARDING_SOLVER=iopddl
export XLA_IOPDDL_SOLVER_PATH="$VIRTUAL_ENV/bin/iopddl"
python -c 'import jax; print(jax.devices("gpu"))'
```

Set the two environment variables before importing JAX. The workload must
enable automatic SPMD partitioning on a device mesh to invoke the solver.

## CI

The native targets run independently. Each uses a persistent Bazel disk
cache scoped by CUDA major version, wheel and toolchain. Changes to the
pinned sources or build scripts create a new key. The previous compatible
cache supplies candidates and Bazel checks individual action inputs.
A five-hour checkpoint transfers unfinished builds to a fresh runner using
a temporary artifact. The final job tests each complete wheel set on CPU.

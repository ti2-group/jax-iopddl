#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/../.." && pwd)"
work_dir="${1:-${repo_dir}/.modern-jax-work}"
wheel_dir="${work_dir}/wheels-cuda"
cuda_version="${CUDA_VERSION:-12.4.1}"
cuda_compute_capabilities="${CUDA_COMPUTE_CAPABILITIES:-}"
python_bin="${PYTHON:-python3}"
wheels="${WHEELS:-jaxlib,jax-cuda-plugin,jax-cuda-pjrt}"

if [[ "${SKIP_PREPARE_SOURCES:-0}" != "1" ]]; then
  "${script_dir}/prepare_sources.sh" "${work_dir}"
fi
cmake -S "${repo_dir}" -B "${work_dir}/iopddl-build" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build "${work_dir}/iopddl-build" -j "${BUILD_JOBS:-8}"
ctest --test-dir "${work_dir}/iopddl-build" --output-on-failure

mkdir -p "${wheel_dir}"
bazel_args=()
if [[ -n "${BAZEL_PATH:-}" ]]; then
  bazel_args+=("--bazel_path=${BAZEL_PATH}")
fi
if [[ -n "${BAZEL_STARTUP_OPTIONS:-}" ]]; then
  bazel_args+=("--bazel_startup_options=${BAZEL_STARTUP_OPTIONS}")
fi
cuda_args=()
if [[ -n "${cuda_compute_capabilities}" ]]; then
  cuda_args+=("--cuda_compute_capabilities=${cuda_compute_capabilities}")
fi
(
  cd "${work_dir}/jax"
  "${python_bin}" build/build.py build \
    --wheels="${wheels}" \
    --cuda_version="${cuda_version}" \
    --local_xla_path="${work_dir}/xla" \
    --output_path="${wheel_dir}" \
    --bazel_options="--jobs=${BUILD_JOBS:-8}" \
    "${cuda_args[@]}" \
    "${bazel_args[@]}"
)

shopt -s nullglob
jax_wheels=("${wheel_dir}"/jax-[0-9]*-py3-none-any.whl)
shopt -u nullglob
if (( ${#jax_wheels[@]} == 0 )); then
  "${python_bin}" -m pip wheel --no-deps \
    --wheel-dir "${wheel_dir}" "${work_dir}/jax"
else
  echo "Reusing Python JAX wheel: ${jax_wheels[0]}"
fi

echo "CUDA wheels: ${wheel_dir}"
echo "IOPDDL: ${work_dir}/iopddl-build/iopddl"

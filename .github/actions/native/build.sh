#!/usr/bin/env bash
set -euo pipefail
case "$CUDA_MAJOR" in
  12) toolkit=12.4.1; targets=sm_60,sm_70,sm_80,compute_86 ;;
  13) toolkit=13.0.0; targets=sm_80,compute_86 ;;
  *) exit 2 ;;
esac
case "$WHEEL" in
  jaxlib) ;;
  plugin|pjrt) WHEEL="jax_cuda${CUDA_MAJOR}_${WHEEL}" ;;
  *) exit 2 ;;
esac
cd "$RUNNER_TEMP/build/jax"
# Configure with the full list so even the jaxlib-only job gets CUDA flags.
python build/build.py build --configure_only --bazel_path="$RUNNER_TEMP/bazel" \
  --wheels=jaxlib,jax-cuda-plugin,jax-cuda-pjrt --cuda_version="$toolkit" \
  --cuda_compute_capabilities="$targets" --local_xla_path="$RUNNER_TEMP/build/xla" \
  --bazel_options=--jobs=4
limit=300m
if [[ "$RESUME" == true ]]; then
  tar --zstd -xf "$RUNNER_TEMP/cache.tar.zst" -C "$RUNNER_TEMP"
  limit=325m
fi
# The disk cache contains completed actions even if Bazel is interrupted.
mkdir -p "$RUNNER_TEMP/cache"
status=0
timeout -k 90s -s INT "$limit" "$RUNNER_TEMP/bazel" --host_jvm_args=-Xmx4096m build \
  --config=cuda_libraries_from_stubs --disk_cache="$RUNNER_TEMP/cache" \
  "//jaxlib/tools:${WHEEL}_wheel" 2>&1 | tee "$RUNNER_TEMP/build.log" || status=$?
echo "::notice::$(df -h --output=avail . | tail -1) free, $(du -sh "$RUNNER_TEMP/cache" | cut -f1) in Bazel cache"
tail -10 "$RUNNER_TEMP/build.log" | tr -d '\r' | sed 's/%/%25/g' | awk '{printf "::notice::%s\n",substr($0,1,450)}'
if [[ "$status" == 124 && "$RESUME" == false ]]; then
  test -d "$RUNNER_TEMP/cache/ac"
  tar -C "$RUNNER_TEMP" -cf - cache | zstd -T2 -1 -o "$RUNNER_TEMP/cache.tar.zst"
  echo 'resume=true' >> "$GITHUB_OUTPUT"
  exit 0
fi
if (( status != 0 )); then exit "$status"; fi
python -m zipfile -t bazel-bin/jaxlib/tools/dist/"$WHEEL"-*.whl
if [[ "$WHEEL" == jaxlib ]]; then
  python - bazel-bin/jaxlib/tools/dist/jaxlib-*.whl <<'PYTHON'
import stat
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as wheel:
    runner = wheel.getinfo("jaxlib/iopddl_request_runner")
    permissions = runner.external_attr >> 16
    if runner.create_system != 3 or not permissions & stat.S_IXUSR:
        raise SystemExit("jaxlib/iopddl_request_runner is not executable in the wheel")
    print(f"Verified executable runner in {sys.argv[1]} ({permissions & 0o777:o})")
PYTHON
fi
mkdir -p "$RUNNER_TEMP/wheel"
cp bazel-bin/jaxlib/tools/dist/"$WHEEL"-*.whl "$RUNNER_TEMP/wheel/"

#!/usr/bin/env bash
# Build the host binary with the package's Bzlmod overrides and no CUDA targets.
set -euo pipefail
work=$(cd "${1:?prepared contest directory}" && pwd)
bazel=$(realpath "${2:?path to Bazel 7.4.1}")
sha256sum --quiet -c "$work/inputs.sha256"
cd "$work/jax"
pkg=xla/hlo/experimental/auto_sharding
"$bazel" --batch build -c opt --repo_env=HERMETIC_PYTHON_VERSION=3.12 \
    --override_module="xla=$work/xla" --override_repository="xla=$work/xla" \
    --jobs="${BUILD_JOBS:-8}" "@xla//$pkg:iopddl_contest"
# Bzlmod gives external dependencies canonical repository names.
runners=(bazel-bin/external/xla*/"$pkg"/iopddl_contest)
test "${#runners[@]}" = 1
"${runners[0]}" --version | grep -E '^OR_TOOLS 9\.12\.'
install -m 755 "${runners[0]}" "$work/jax-iopddl-contest"

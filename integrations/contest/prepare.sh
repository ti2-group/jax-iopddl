#!/usr/bin/env bash
# Usage: prepare.sh FRESH_BUILD_DIR [JSON_HPP] [LOCAL_CHECKOUTS]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
modern="$here/../modern_jax"
source "$modern/versions.env"
mkdir "${1:?fresh build directory}"
work=$(cd "$1" && pwd)
header=${2:-"$work/json.hpp"}
if [[ -z ${2:-} ]]; then
    curl -fsSL --retry 3 https://raw.githubusercontent.com/scanhex/iopddl/6258e2c399a8cc4734d643caf7a71cccb1c68ea1/external/nlohmann_json/single_include/nlohmann/json.hpp -o "$header"
fi
printf '%s  %s\n' f98b7c9ed662e038318867a8249a064f590af4f5ef1537b85bce659a32dc1e34 "$header" | sha256sum -c -
if [[ -n ${3:-} ]]; then
    export JAX_IOPDDL_SOURCE_CACHE="$3"
fi
bash "$modern/prepare_sources.sh" "$work"
# Never advertise this private tree as a normal wheel workspace.
echo contest > "$work/.prepared"
pkg=xla/hlo/experimental/auto_sharding
dest="$work/xla/$pkg"
upstream="$dest/auto_sharding_cpsat_for_problem.cc"
printf '%s  %s\n' 0501cc209e8f1a84d14ea12f9ce566105e319847dd503e002bd0e7d993b09404 "$upstream" | sha256sum -c -
patch -F0 -o "$dest/contest_problem.cc" "$upstream" < "$here/contest.patch"
cp "$here"/contest_{driver.cc,observer.h,solver.h} "$dest/"
cp "$header" "$dest/contest_json.hpp"
cat "$here/BUILD.fragment" >> "$dest/BUILD"
sha256sum "$dest"/{BUILD,contest*} "$work/jax/MODULE.bazel" > "$work/inputs.sha256"

#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/../.." && pwd)"
source "${script_dir}/versions.env"

work_dir="${1:-${repo_dir}/.modern-jax-work}"
jax_dir="${work_dir}/jax"
xla_dir="${work_dir}/xla"
marker="${work_dir}/.prepared"
jax_overlay="${script_dir}/overlays/jax"
xla_overlay="${script_dir}/overlays/xla"

inputs=("${script_dir}/prepare_sources.sh" "${script_dir}/versions.env" "${script_dir}/live-outputs.patch" "${script_dir}/request-wheel.patch")
for root in "${jax_overlay}" "${xla_overlay}"; do
  while IFS= read -r -d '' file; do inputs+=("${file}"); done \
    < <(find "${root}" -type f -print0 | sort -z)
done
fingerprint="$({
  printf '%s\n' "${JAX_COMMIT}" "${XLA_COMMIT}" "${AUTOSHARDING_RESTORE_COMMIT}"
  git hash-object "${inputs[@]}"
} | git hash-object --stdin)"

mkdir -p "${work_dir}"
if [[ -f "${marker}" ]]; then
  if [[ -f "${jax_dir}/MODULE.bazel" && -f "${xla_dir}/MODULE.bazel" && \
        "$(<"${marker}")" == "${fingerprint}" ]]; then
    echo "Sources already prepared in ${work_dir}"
    exit 0
  fi
  echo "Prepared inputs changed; choose a fresh work directory: ${work_dir}" >&2
  exit 2
fi

checkout_commit() {
  local repository="$1" destination="$2" commit="$3"
  if [[ ! -d "${destination}/.git" ]]; then
    [[ ! -e "${destination}" ]] || {
      echo "Refusing to overwrite ${destination}" >&2; exit 2;
    }
    git clone --filter=blob:none --no-checkout "${repository}" "${destination}"
  fi
  git -C "${destination}" fetch --depth=1 origin "${commit}"
  git -C "${destination}" checkout --detach "${commit}"
}

pkg=xla/hlo/experimental/auto_sharding
if [[ -n ${JAX_IOPDDL_SOURCE_CACHE:-} ]]; then
  # Read only the pinned trees, including when a cluster checkout is shallow.
  mkdir "${jax_dir}" "${xla_dir}"
  git -C "$JAX_IOPDDL_SOURCE_CACHE/jax" archive "$JAX_COMMIT" | tar -xf - -C "$jax_dir"
  git -C "$JAX_IOPDDL_SOURCE_CACHE/xla" archive "$XLA_COMMIT" | tar -xf - -C "$xla_dir"
  git -C "$JAX_IOPDDL_SOURCE_CACHE/xla" archive "$AUTOSHARDING_RESTORE_COMMIT" "$pkg" | tar -xf - -C "$xla_dir"
else
  checkout_commit https://github.com/jax-ml/jax.git "${jax_dir}" "${JAX_COMMIT}"
  checkout_commit https://github.com/openxla/xla.git "${xla_dir}" "${XLA_COMMIT}"
  git -C "${xla_dir}" fetch --depth=1 origin "${AUTOSHARDING_RESTORE_COMMIT}"
  git -C "${xla_dir}" checkout "${AUTOSHARDING_RESTORE_COMMIT}" -- "$pkg"
fi

# These snapshots are the audited final sources, not another historical patch
# sequence. This also makes the deployment independent of patch application
# order and guarantees that the gather/slice lowering costs are present.
cp -a "${jax_overlay}/." "${jax_dir}/"
cp -a "${xla_overlay}/." "${xla_dir}/"
git -C "${xla_dir}" apply "${script_dir}/live-outputs.patch"
git -C "${jax_dir}" apply "${script_dir}/request-wheel.patch"
printf '%s\n' "${fingerprint}" > "${marker}"

echo "Prepared JAX: ${jax_dir}"
echo "Prepared XLA: ${xla_dir}"

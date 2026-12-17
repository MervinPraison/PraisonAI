#!/usr/bin/env bash
set -Eeuo pipefail

package="${1:?expected a PyPI distribution name}"
version="${2:?expected a candidate version}"
module="${package//-/_}"

# Name the step that is running, so a failure says where it stopped. The
# release jobs only show "Command failed with exit code 1" otherwise.
current_step="starting"
step() {
  current_step="$1"
  printf '\n== smoke %s==%s: %s\n' "$package" "$version" "$current_step" >&2
}
on_error() {
  local status=$?
  printf '\n::error title=Wheel smoke test failed::%s==%s failed at step: %s (exit %s)\n' \
    "$package" "$version" "$current_step" "$status" >&2
  exit "$status"
}
trap on_error ERR

step "find the built wheel"
shopt -s nullglob
wheels=("$PWD/dist/$module-$version"-*.whl)
if (( ${#wheels[@]} != 1 )); then
  printf 'Expected one wheel for %s==%s, found %s\n' "$package" "$version" "${#wheels[@]}" >&2
  exit 1
fi
wheel="${wheels[0]}"
if ! smoke_python=$(command -v python3.11); then
  echo 'Python 3.11 must be available on PATH' >&2
  exit 1
fi

smoke_dir=$(mktemp -d)
trap 'rm -rf "$smoke_dir"' EXIT
cd "$smoke_dir"

# Package code and build dependencies run without the release credentials.
clean() {
  env -i PATH="$PATH" PRAISONAI_HOME="$smoke_dir/praisonai" \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    XDG_CONFIG_HOME="$smoke_dir/config" XDG_DATA_HOME="$smoke_dir/data" "$@"
}

# --refresh: the sibling packages this wheel pins (praisonaiagents and the
# split tiers) are usually published minutes earlier in the same job. uv
# caches PyPI's simple index for up to 10 minutes (max-age=600), so without
# it the resolver can still see the previous release and report the new pin
# as unsatisfiable, as in the 4.8.8 wrapper release.
smoke_install() {
  local venv="$1"
  local python="$venv/bin/python"
  local label="${venv##*/}"
  step "$label: create venv"
  clean uv --no-config venv --python "$smoke_python" "$venv"
  if [[ $# == 2 ]]; then
    step "$label: install previous release ($2)"
    clean uv --no-config pip install --refresh --python "$python" "$2"
  fi
  step "$label: install $(basename "$wheel") and its dependencies from PyPI"
  # PyPI's JSON API (which the release job waits on) can show a sibling
  # release before the simple index that uv resolves from does, so a fresh
  # pin can still read as unsatisfiable for a few minutes (4.9.2 wrapper,
  # twice). Retry before calling it a real failure.
  local attempt rc
  for attempt in 1 2 3 4 5 6; do
    rc=0
    clean uv --no-config pip install --refresh --python "$python" "$wheel" || rc=$?
    (( rc == 0 )) && break
    (( attempt < 6 )) || return "$rc"
    printf 'Install attempt %s failed (exit %s); retrying in 60s for the PyPI index to catch up\n' "$attempt" "$rc" >&2
    sleep 60
  done
  step "$label: uv pip check"
  clean uv --no-config pip check --python "$python"
  step "$label: import $module and check installed version"
  clean "$python" -I -c '
import sys
from importlib import import_module, metadata

distribution, module, expected = sys.argv[1:]
installed = metadata.version(distribution)
assert installed == expected, f"{distribution}: installed {installed}, expected {expected}"
import_module(module)
' "$package" "$module" "$version"
  if [[ "$package" != praisonaiagents ]]; then
    step "$label: $package --help"
    clean "$venv/bin/$package" --help > /dev/null
  fi
  if [[ "$package" == praisonai-mcp ]]; then
    step "$label: load the bundled connector catalog"
    clean "$python" -I -c '
from praisonai_mcp.connect.connectors_catalog import get_connector

entry = get_connector("openai-docs")
assert entry and entry.url == "https://developers.openai.com/mcp"
'
  fi
}

smoke_install "$smoke_dir/fresh"
if [[ "$package" == praisonai ]]; then
  smoke_install "$smoke_dir/upgrade" "praisonai<$version"
fi

step "done"
printf 'Smoke test passed for %s==%s\n' "$package" "$version" >&2

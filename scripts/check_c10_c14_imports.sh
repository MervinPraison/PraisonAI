#!/usr/bin/env bash
# Import-direction gate for the small packages (C10 to C14).
# Usage: check_c10_c14_imports.sh <train|browser|mcp|sandbox|deploy>
#
# - The package must not import the praisonai wrapper outside _wrapper_bridge.py,
#   because it has to work without the wrapper installed.
# - It must not import praisonai_code at module level. Indented, lazy imports are allowed.
# - Hot paths of praisonai-code and praisonaiagents must not import it at module level.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

NAME="${1:?usage: check_c10_c14_imports.sh <train|browser|mcp|sandbox|deploy>}"
MODULE="praisonai_$NAME"
ROOT="src/praisonai-$NAME/$MODULE"
HOT_PATHS=(
  src/praisonai-code/praisonai_code/cli/{main,app,commands/run,commands/chat,commands/code}.py
  src/praisonai-agents/praisonaiagents/sandbox/{manager,protocols,config}.py
)

for path in "$ROOT/__init__.py" "${HOT_PATHS[@]}"; do
  [ -f "$path" ] || { echo "FAIL: $path not found"; exit 1; }
done

# refuse <message> <indent> <module> <grep arguments>
refuse() {
  if grep -nE "^$2(from|import)[[:space:]]+$3([[:space:].,]|\$)" "${@:4}"; then
    echo "FAIL: $1"
    exit 1
  fi
}

refuse "$MODULE imports the praisonai wrapper" '[[:space:]]*' praisonai \
  -r --include='*.py' --exclude=_wrapper_bridge.py "$ROOT"
refuse "module-level praisonai_code import in $MODULE" '' praisonai_code \
  -r --include='*.py' "$ROOT"
for path in "${HOT_PATHS[@]}"; do
  refuse "module-level $MODULE import in hot path $path" '[[:space:]]*' "$MODULE" <(head -n 80 "$path")
done

echo "$MODULE import gates passed"

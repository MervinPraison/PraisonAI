#!/usr/bin/env bash
# Commit generated files to main, and keep trying while other workflows push to it.
# Usage: push_generated.sh <commit message> <file>...
#
# Several workflows start on the same push to main and each commits its own files,
# so main has often moved by the time one of them is ready.
set -euo pipefail

message="${1:?usage: push_generated.sh <commit message> <file>...}"
shift
[ "$#" -gt 0 ] || { echo "push_generated.sh: name the files to commit" >&2; exit 2; }

git config user.name "MervinPraison"
git config user.email "454862+MervinPraison@users.noreply.github.com"
git add -- "$@"
if git diff --cached --quiet; then
  echo "No changes in the generated files"
  exit 0
fi
git commit -m "$message"

for attempt in 1 2 3 4 5; do
  if git pull --rebase --autostash origin main && git push origin HEAD:main; then
    exit 0
  fi
  git rebase --abort 2>/dev/null || true
  echo "Push attempt $attempt failed"
  [ "$attempt" = 5 ] || sleep "$((attempt * ${PUSH_RETRY_SECONDS:-5}))"
done
exit 1

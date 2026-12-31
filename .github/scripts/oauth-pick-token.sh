#!/usr/bin/env bash
# Pick a working Claude Code OAuth token: the preferred one, or the next one
# when it is at its usage limit or revoked. Needs the `claude` command.
# Env: CLAUDE_CODE_OAUTH_TOKEN, CLAUDE_CODE_OAUTH_TOKEN_B, CLAUDE_CODE_OAUTH_TOKEN_C, CLAUDE_OAUTH_ACTIVE
# Out: GITHUB_OUTPUT token, slot
set -euo pipefail

PRIMARY="${CLAUDE_CODE_OAUTH_TOKEN:-}"
SECONDARY="${CLAUDE_CODE_OAUTH_TOKEN_B:-}"
TERTIARY="${CLAUDE_CODE_OAUTH_TOKEN_C:-}"

case "$(tr '[:upper:]' '[:lower:]' <<< "${CLAUDE_OAUTH_ACTIVE:-primary}")" in
  tertiary|c|3) ORDER=(tertiary secondary primary) ;;
  secondary|b|2) ORDER=(secondary primary tertiary) ;;
  *) ORDER=(primary secondary tertiary) ;;
esac

# Print ok, auth (rejected), limit or error. Asks through Claude Code with the
# model the jobs use, because the API answers a direct call with HTTP 429 for
# every OAuth token. An empty directory keeps repository settings out. Some
# Claude Code versions exit 0 on an API error, so read the answer too. Retries
# ride out a short API error, so that it does not move the run to another login;
# a usage limit is not retried.
probe_token() {
  local dir
  dir=$(mktemp -d)
  if (
    cd "$dir"
    unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN CLAUDE_CODE_OAUTH_TOKEN_B CLAUDE_CODE_OAUTH_TOKEN_C
    export CLAUDE_CODE_OAUTH_TOKEN="$1" CLAUDE_CONFIG_DIR="$dir/config" CLAUDE_CODE_MAX_RETRIES=5
    timeout -k 5 60 claude -p --model claude-sonnet-5-6 --effort low --tools "" \
      --system-prompt "Reply with OK." --setting-sources "" --strict-mcp-config \
      --no-session-persistence --disable-slash-commands OK < /dev/null
  ) > "$dir/out" 2>&1 && ! grep -qiE 'api error|hit your .*limit' "$dir/out"; then
    echo ok
  elif grep -qiE '\b401\b|authentication|oauth token|revoked|expired|/login|not logged in|subscription' "$dir/out"; then
    echo auth
  elif grep -qi 'hit your .*limit' "$dir/out"; then
    echo limit
  else
    echo error
  fi
  rm -rf "$dir" || true
}

SELECTED_SLOT="" SELECTED_TOKEN=""
FALLBACK_SLOT="" FALLBACK_TOKEN="" FALLBACK_RANK=0
for slot in "${ORDER[@]}"; do
  case "$slot" in
    primary) token=$PRIMARY ;;
    secondary) token=$SECONDARY ;;
    tertiary) token=$TERTIARY ;;
  esac
  [[ -n "$token" ]] || continue
  state=$(probe_token "$token")
  if [[ "$state" == ok ]]; then
    SELECTED_SLOT=$slot
    SELECTED_TOKEN=$token
    break
  fi
  echo "::warning::Claude OAuth token $slot did not pass its check ($state)"
  # If none passes, a brief error is the likeliest to clear, then a usage limit.
  case "$state" in error) rank=3 ;; limit) rank=2 ;; *) rank=1 ;; esac
  if (( rank > FALLBACK_RANK )); then
    FALLBACK_SLOT=$slot
    FALLBACK_TOKEN=$token
    FALLBACK_RANK=$rank
  fi
done

if [[ -z "$SELECTED_TOKEN" ]]; then
  if [[ -z "$FALLBACK_TOKEN" ]]; then
    echo "::error::No Claude OAuth token configured"
    exit 1
  fi
  SELECTED_TOKEN=$FALLBACK_TOKEN
  SELECTED_SLOT="${FALLBACK_SLOT}-unprobed"
  echo "::warning::No Claude OAuth token passed its check; using ${SELECTED_SLOT}"
fi

echo "::notice::Claude OAuth slot: ${SELECTED_SLOT}"

if [[ -z "${GITHUB_OUTPUT:-}" ]]; then
  echo "slot=${SELECTED_SLOT}"
  exit 0
fi

{
  echo "token<<EOF"
  echo "$SELECTED_TOKEN"
  echo "EOF"
  echo "slot=${SELECTED_SLOT}"
} >> "$GITHUB_OUTPUT"

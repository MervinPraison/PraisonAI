#!/usr/bin/env bash
# Sign a local macOS development build of PraisonAI Desktop with a persistent
# self-signed certificate ("PraisonLocalDev") so macOS TCC permissions
# (Screen Recording, Accessibility, Microphone, Apple Events) remain bound
# to a stable designated requirement across local dev rebuilds.
#
# Ad-hoc signing (`-`) changes the CDHash on every rebuild, causing macOS TCC
# to re-prompt or silently deny Screen Recording / Accessibility permissions.
#
# Usage:
#   ./scripts/sign-local-dev.sh --check
#   ./scripts/sign-local-dev.sh --sign src-tauri/target/debug/bundle/macos/PraisonAI.app
#   PRAISONAI_DEV_SIGN_IDENTITY="PraisonLocalDev" ./scripts/sign-local-dev.sh --sign <app>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENTITLEMENTS="$DESKTOP_DIR/src-tauri/entitlements.plist"
IDENTITY="${PRAISONAI_DEV_SIGN_IDENTITY:-PraisonLocalDev}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--check | --sign <path/to/PraisonAI.app> | --help]

Environment:
  PRAISONAI_DEV_SIGN_IDENTITY   Keychain code-signing identity (default: PraisonLocalDev)

Why this exists:
  Ad-hoc signatures (\`-\`) produce a new CDHash on every rebuild, which resets
  macOS TCC grants (Screen Recording, Accessibility, Microphone, Apple Events).
  Signing local builds with a persistent self-signed certificate keeps TCC
  grants intact across rebuilds.

Creating the persistent certificate once (Keychain Access):
  1. Open Keychain Access -> Certificate Assistant -> Create a Certificate...
  2. Name:              PraisonLocalDev
  3. Identity Type:     Self Signed Root
  4. Certificate Type:  Code Signing
  5. Keychain:          login
  6. Double-click "PraisonLocalDev" -> Trust -> Code Signing -> Always Trust.
  7. Run:
       APPLE_SIGNING_IDENTITY="PraisonLocalDev" cargo tauri build
     or sign an existing bundle with:
       $(basename "$0") --sign src-tauri/target/debug/bundle/macos/PraisonAI.app
EOF
}

check_identity() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: macOS codesign is only available on Darwin" >&2
    exit 1
  fi
  if security find-identity -v -p codesigning 2>/dev/null | grep -Fq "\"$IDENTITY\""; then
    echo "ok: found code-signing identity \"$IDENTITY\" in keychain"
    return 0
  fi
  echo "missing: code-signing identity \"$IDENTITY\" not found in login keychain." >&2
  echo "" >&2
  usage >&2
  return 1
}

sign_bundle() {
  local app_path="${1:-}"
  if [[ -z "$app_path" || ! -d "$app_path" ]]; then
    echo "error: .app bundle directory not found: ${app_path:-<empty>}" >&2
    exit 1
  fi
  if [[ ! -f "$ENTITLEMENTS" ]]; then
    echo "error: entitlements plist not found at $ENTITLEMENTS" >&2
    exit 1
  fi
  check_identity
  echo "signing $app_path with identity \"$IDENTITY\"..."
  codesign \
    --force \
    --deep \
    --options runtime \
    --entitlements "$ENTITLEMENTS" \
    --sign "$IDENTITY" \
    "$app_path"
  echo "verifying $app_path..."
  codesign --verify --deep --strict --verbose=2 "$app_path"
  echo "done: $app_path signed with \"$IDENTITY\" (TCC grants will persist across rebuilds)"
}

case "${1:-}" in
  --check)
    check_identity
    ;;
  --sign)
    sign_bundle "${2:-}"
    ;;
  --help|-h|"")
    usage
    ;;
  *)
    echo "error: unknown option: $1" >&2
    usage >&2
    exit 2
    ;;
esac

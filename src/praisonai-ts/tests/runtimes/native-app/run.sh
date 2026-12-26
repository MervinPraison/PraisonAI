#!/usr/bin/env bash
# Runs the packed praisonai/mobile in a real React Native app on Android.
#
#   run.sh build   packs the package and makes the app (Node, JDK 17 or later, Android SDK)
#   run.sh test    runs the app on the emulator or phone that adb finds
#   run.sh         both
#
#   WORK=<folder>          where the app goes; `test` needs the one of `build`
#   REACT_NATIVE=<version> 0.79 or later, or `latest`
#   ABI=<name>             x86_64; arm64-v8a for most phones and for emulators on Apple computers
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
what=${1:-all}
WORK=${WORK:-$(mktemp -d)}
case $WORK in
  /*) ;;
  *) WORK="$PWD/$WORK" ;;
esac
app=$WORK/app
apk=$app/android/app/build/outputs/apk/release/app-release.apk

build() {
  rm -rf "$app" "$WORK"/praisonai-*.tgz
  mkdir -p "$WORK"
  (cd "$here/../../.." && npm pack --pack-destination "$WORK")

  # The project is React Native's own template, so no android/ folder has to be kept here.
  (cd "$WORK" && npx --yes @react-native-community/cli@21.1.2 init PraisonTest --directory "$app" \
    --version "${REACT_NATIVE:-0.89.1}" --package-name com.praisontest --pm npm --skip-install --skip-git-init)
  (cd "$app" && npm install --no-audit --no-fund --loglevel=error "$WORK"/praisonai-*.tgz)
  rm -f "$app/App.tsx"
  cp "$here/App.js" "$app/App.js"

  # A release build refuses http://, which only this test needs: its server is on the build machine.
  local manifest=$app/android/app/src/main/AndroidManifest.xml
  node -e '
    const fs = require("fs"), [file] = process.argv.slice(1);
    const text = fs.readFileSync(file, "utf8").replace(/\s*android:usesCleartextTraffic="[^"]*"/, "")
      .replace("<application", "<application android:usesCleartextTraffic=\"true\"");
    fs.writeFileSync(file, text);' "$manifest"
  grep -q 'usesCleartextTraffic="true"' "$manifest"

  # The release build: only there Hermes compiles the code, and nothing comes from Metro at run time.
  (cd "$app/android" && ./gradlew :app:assembleRelease --no-daemon --console=plain "-PreactNativeArchitectures=${ABI:-x86_64}")
  ls -l "$apk"
}

run_on_device() {
  pids=()
  trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
  node "$here/server.mjs" &
  pids+=($!)
  curl -sf --retry 20 --retry-delay 1 --retry-connrefused http://127.0.0.1:8787/last >/dev/null

  adb reverse tcp:8787 tcp:8787
  adb install -r "$apk"
  adb logcat -c
  # A pipe would wait for `adb logcat`, which never ends by itself.
  rm -f "$WORK/log"
  mkfifo "$WORK/log"
  adb logcat -v time -s ReactNativeJS:V AndroidRuntime:E >"$WORK/log" &
  pids+=($!)
  local code=0
  adb shell am start -W -n com.praisontest/.MainActivity &
  node "$here/read-log.mjs" 300 <"$WORK/log" || code=$?
  rm -f "$WORK/log"
  if [ "$code" != 0 ]; then
    echo '--- the last errors of the device'
    adb logcat -d -t 200 '*:E' || true
  fi
  return "$code"
}

case $what in
  build) build ;;
  test) run_on_device ;;
  all) build; run_on_device ;;
  *) echo "run.sh [build|test]" >&2; exit 2 ;;
esac

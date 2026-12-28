# Installing the PraisonAI desktop app

Every release attaches five primary platform packages. Pick yours:

| Platform | Download |
|---|---|
| macOS, Apple silicon (M1–M4) | `PraisonAI-<version>-macos-apple-silicon.dmg` |
| macOS, Intel | `PraisonAI-<version>-macos-intel.dmg` |
| Windows 10/11, 64-bit | `PraisonAI-<version>-windows-x64-setup.exe` |
| Linux, 64-bit (Debian/Ubuntu) | `PraisonAI-<version>-linux-x64.deb` |
| Linux, 64-bit (Fedora/RHEL/openSUSE) | `PraisonAI-<version>-linux-x64.rpm` |

There is no universal or cross-platform build. Tauri produces one binary per
architecture, and a wrong-arch download fails when you launch it rather than
when you install it — which is a worse place to find out.

When release signing secrets are configured in CI, macOS builds are Developer ID
signed and notarized and Windows binaries are signed with Azure Artifact
Signing. Forked or local releases without signing secrets fall back to unsigned
or ad-hoc builds; each platform's behavior is detailed below.

---

## macOS

Not sure which Mac you have:  → About This Mac. "Chip" means Apple silicon,
"Processor" means Intel.

### Install via Homebrew

```sh
brew install --cask mervinpraison/tap/praisonai
```

To upgrade later:

```sh
brew upgrade --cask praisonai
```

> **Note:** On ad-hoc signed releases (when Apple Developer ID notarization is not configured), see the quarantine note below if Gatekeeper blocks the first launch.

### Desktop CLI (`praisonai-desktop`)

Installing via Homebrew Cask on macOS, `.deb`/`.rpm` on Linux, or the NSIS installer on Windows also puts `praisonai-desktop` on your `PATH` so you can inspect and drive the live app from the terminal:

```sh
praisonai-desktop --version
praisonai-desktop open
praisonai-desktop doctor
praisonai-desktop engine health
praisonai-desktop computer permissions
praisonai-desktop computer status
praisonai-desktop computer task "describe what is on screen" --mode dry-run
praisonai-desktop api GET /computer/doctor
```

- **Launch or focus the GUI:** `praisonai-desktop open` launches the desktop window (or focuses it if already running).
- **macOS DMG installs:** dragging the `.dmg` to `/Applications` does not create a `PATH` symlink automatically. Either install via Homebrew Cask above or link it manually:
  ```sh
  sudo ln -sf /Applications/PraisonAI.app/Contents/MacOS/praisonai-desktop /usr/local/bin/praisonai-desktop
  ```
- **Ad-hoc macOS builds:** if macOS Gatekeeper blocks running `praisonai-desktop` from the terminal on an ad-hoc build, clear quarantine on the app bundle first with `xattr -dr com.apple.quarantine /Applications/PraisonAI.app`.
- **Windows:** the NSIS installer registers `%LOCALAPPDATA%\PraisonAI\bin` on your User `PATH`; open a **new terminal** window after installation so the updated `PATH` takes effect.

### Signed & notarized releases

Official releases built with Apple Developer ID credentials are signed,
notarized, and stapled, so Gatekeeper opens them directly after you drag
**PraisonAI** to Applications. Signed releases also support cryptographically
verified auto-updates (the updater archive is repacked and signed *after*
notarization stapling).

### Ad-hoc signed releases (when Developer ID secrets are not set)

Gatekeeper refuses an app it cannot verify. Ad-hoc builds carry an ad-hoc
signature (`-`), which makes the signature *valid* but not *trusted* — so macOS
says it cannot check for malicious software, or that the developer is
unidentified. Auto-update is automatically disabled on ad-hoc macOS builds so
an update never wipes your Screen Recording or Accessibility TCC permissions.

1. Drag **PraisonAI** to Applications.
2. **Right-click** it → **Open** → **Open**.

That once is enough; afterwards it launches normally.

If macOS still refuses, clear the quarantine attribute your browser added when
it downloaded the file:

```sh
xattr -dr com.apple.quarantine /Applications/PraisonAI.app
```

### If you see *"PraisonAI is damaged and can't be opened"*

That message means something different, and right-click → Open will **not**
get past it: macOS says "damaged" when a signature is present but *invalid*,
not when one is merely untrusted.

**v4.7.2 shipped in exactly that state.** The bundle was never signed, so the
only signature on it was the one the Rust linker leaves on the executable, and
that signature declares a resource seal an unsigned bundle does not have. Every
Mac rejected it. Use v4.7.3 or later; the release build refuses to attach a
macOS bundle whose signature does not verify inside the DMG.

## Windows

It installs for the current user only, into `%LOCALAPPDATA%`, so it never asks
for an administrator password.

If the app needs the WebView2 runtime and it is missing, the installer fetches
it. Windows 11 and up-to-date Windows 10 already have it.

Maintainers can check a build in CI with `tools/windows-install-smoke.ps1`. It
runs the installer silently, starts the app with a ready Python environment,
waits until the engine reports the expected version, and uninstalls the app. It
does not check **Set up PraisonAI**, the button a clean machine shows first.

### Code signing & Windows 11 Smart App Control (honest status)

- **Desktop shell & NSIS installer:** Official releases built with Azure
  Artifact Signing sign both `praisonai-desktop.exe` and the NSIS setup
  installer. Unsigned/fallback builds trigger Windows SmartScreen (*"Windows
  protected your PC"*): click **More info**, then **Run anyway**.
- **Windows 11 Smart App Control (SAC) & the local Python engine:** Even when
  the Tauri shell and installer are signed via Azure Artifact Signing, Windows
  11 Smart App Control in **Enforcement** mode inspects every `.exe`, `.pyd`,
  and `.dll` executed inside the local Python virtual environment. There are
  two paths to satisfy SAC Enforcement:
  - **Option A (pre-signed venv):** ship or sign every binary/wheel inside the
    managed venv with an Authenticode certificate (heavyweight, ~500 MB+
    per release).
  - **Option B (thin PSF-signed Python):** rely on the official PSF-signed
    Python runtime plus pure-Python or signed wheels (fast, small installer,
    though unsigned third-party native `.pyd` extensions can still be blocked
    by SAC Enforcement).
  Today PraisonAI uses the thin local-provisioned environment (Option B style)
  so downloads stay small; users running Windows 11 with Smart App Control in
  strict Enforcement mode may need to evaluate or relax SAC for third-party
  native Python wheels until full Option A wheel signing is enabled.

### Clean uninstall

Uninstalling PraisonAI via Windows **Installed apps** / **Add or remove
programs** runs an optional NSIS post-uninstall prompt asking whether you also
want to delete `%APPDATA%\PraisonAI` (the managed Python environment and cached
recordings, ~1 GB). Answering **No** preserves your data and conversations;
answering **Yes** removes the folder cleanly. Silent uninstalls (`/S`) skip the
prompt and preserve `%APPDATA%\PraisonAI` automatically.

## Linux

### Debian / Ubuntu (`.deb`)

```sh
sudo apt install ./PraisonAI-<version>-linux-x64.deb
```

`apt` rather than `dpkg -i`, so the WebKitGTK and Ayatana AppIndicator
dependencies are resolved rather than reported.

### Fedora / RHEL / openSUSE (`.rpm`)

```sh
sudo dnf install ./PraisonAI-<version>-linux-x64.rpm
```

(On openSUSE: `sudo zypper install ./PraisonAI-<version>-linux-x64.rpm`.)

### Compatibility floor, AppImage, and Wayland notes

- **Debian 12 (`glibc 2.36`) floor:** Both `.deb` and `.rpm` packages are built
  inside a `debian:12` container (`glibc 2.36`), so they run on Debian 12+,
  Ubuntu 22.04/24.04+, Fedora 38+, and newer distributions. On older
  distributions with glibc < 2.36, build from source instead.
- **AppImage (opt-in only):** `.AppImage` is intentionally omitted from default
  release assets because AppImage requires `libfuse2` (removed by default in
  Ubuntu 24.04) and can misbehave on some Wayland/Mesa combinations. Power users
  who want an AppImage can build one explicitly from source with
  `cargo tauri build --bundles appimage`.
- **GNOME Wayland (Tier-2 support):** Full Computer Use overlay positioning and
  global hotkeys are Tier-1 on X11 and macOS/Windows; GNOME Wayland runs in
  Tier-2 mode via XDG Desktop Portal (`ashpd` / `RemoteDesktop` + `ScreenCast`),
  where global window positioning and some passive hotkeys are restricted by the
  Wayland compositor.

---

## What happens the first time you open it

The app needs a Python environment to run its engine and will offer to build
one: it fetches `uv`, installs a pinned CPython, creates a virtual environment,
and installs `praisonaiagents` into it. Roughly 500 MB, once.

Nothing is installed system-wide, and nothing is written inside the app itself.
The environment and your conversations live together in one folder:

| Platform | Where |
|---|---|
| macOS | `~/Library/Application Support/PraisonAI` |
| Windows | `%APPDATA%\PraisonAI` |
| Linux | `~/.local/share/PraisonAI` (or `$XDG_DATA_HOME/PraisonAI`) |

To remove the app completely, uninstall it (on Windows, accept the optional
post-uninstall cleanup prompt) and delete that folder if it remains.

## Image generation

Choose **MiniMax H3 Image**, **MiniMax H3 Image Highspeed**, or **MiniMax image-01**
in the **Images** tab and set `MINIMAX_API_KEY`
in the engine environment or in `~/.praisonai/.env`. For the China endpoint,
set `MINIMAX_IMAGE_REGION=cn_zh` in the engine environment. The default is `global_en`.

The engine sends image requests to the regional MiniMax image endpoint and
saves the result in the data folder for preview. All sizes in the image picker
are supported.

Choose **Nano Banana 2 (Yir)** or **GPT Image 2 (Yir)** and set `YIR_API_KEY`
(from [yir.ai](https://yir.ai)) the same way. Yir runs each image as a job,
maps the picker size to an aspect ratio, and the engine waits for the result.

## Video generation

The **Video** tab has a model picker. MiniMax video-01 (Replicate) is a preset,
not the only option — SDK-capable providers (OpenAI Sora, Google Veo 3.1) are
selectable once their key is set. Add the relevant key to the `.env` file inside
the data folder above:

| Key | Unlocks |
|---|---|
| `REPLICATE_API_TOKEN` | MiniMax video-01 |
| `OPENAI_API_KEY` | Sora 2 |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Veo 3.1 |
| `YIR_API_KEY` | Seedance 2.0 Mini through Yir. Set it in the engine environment or `~/.praisonai/.env`. |
| `LOOPLING_API_KEY` | Seedance 2.6 Flash, Kling 4.0 and HappyWan through [loopling](https://loopling.ai/developers). Set it the same way. |
| `HARYAI_API_KEY` | Seedance 2.6 and Seedance 2.6 Flash through [HaryAI](https://haryai.com/en/docs/video), a third-party gateway. Set it the same way. |

Models without a configured key appear disabled in the dropdown.

loopling clips are 5 seconds, 720p, 16:9, with sound. Requests carry
`"metadata": {"client": "praisonai"}`, which names the app and nothing about you.

HaryAI clips are 5 seconds, 720p, 16:9, with sound.

## If it will not start

The window shows the reason and the engine log. The two common ones:

- **"No usable Python"** — the setup screen offers to build the environment.
  If it fails, the step that failed is named along with what it printed.
- **"Engine did not report ready in time"** — the first import of the ML stack
  is slow on a cold machine. Give it a minute; if it persists, the Engine log
  in the sidebar has the traceback.

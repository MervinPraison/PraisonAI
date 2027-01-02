/**
 * The release pipeline has four moving parts that must agree, and none of
 * them fails loudly when they do not:
 *
 *   - the workflow jobs & matrix, which decide what gets built and verified
 *   - tauri.conf.json's bundle targets, hooks, and signing defaults
 *   - macOS Info.plist + Windows NSIS hook files
 *   - INSTALL.md, which tells people the exact filenames to download
 *
 * A release that quietly ships four assets instead of five is worse than
 * one that fails, because nobody notices. Each check below locks in a real
 * regression guard for Stage 2D and earlier release incidents.
 */
import { execFileSync } from 'node:child_process';
import {
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
import test from 'node:test';
import { releaseVersion, setReleaseVersion } from '../../tools/set-release-version.mjs';

const root = new URL('../../../../', import.meta.url);
const workflow = readFileSync(new URL('.github/workflows/desktop-release.yml', root), 'utf8');
const ci = readFileSync(new URL('.github/workflows/desktop.yml', root), 'utf8');
const config = JSON.parse(
  readFileSync(new URL('src/praisonai-desktop/src-tauri/tauri.conf.json', root), 'utf8'));
const infoPlist = readFileSync(
  new URL('src/praisonai-desktop/src-tauri/Info.plist', root), 'utf8');
const nsisHooks = readFileSync(
  new URL('src/praisonai-desktop/src-tauri/nsis/hooks.nsh', root), 'utf8');
const install = readFileSync(new URL('src/praisonai-desktop/INSTALL.md', root), 'utf8');
const ui = readFileSync(new URL('src/praisonai-desktop/ui/index.html', root), 'utf8');

function stripComments(text) {
  return text
    .split('\n')
    .filter((line) => !/^\s*#/.test(line))
    .join('\n');
}

/**
 * All primary release deliverables across `build` (macOS + Windows matrix)
 * and `build-linux` (Debian 12 container emitting .deb and .rpm).
 */
function deliverables() {
  const found = [];
  for (const block of workflow.split(/-\s+runner:/).slice(1)) {
    const bundles = /bundles:\s*(\S+)/.exec(block);
    const asset = /asset:\s*(\S+)/.exec(block);
    const ext = /ext:\s*(\S+)/.exec(block);
    if (bundles && asset && ext) {
      found.push({
        bundles: bundles[1].split(','),
        asset: asset[1],
        ext: ext[1],
        filename: `${asset[1]}.${ext[1]}`,
      });
    }
  }
  const linuxBundles = /--target x86_64-unknown-linux-gnu --bundles ([\w,]+)/.exec(workflow);
  if (linuxBundles) {
    for (const b of linuxBundles[1].split(',')) {
      found.push({
        bundles: [b],
        asset: 'linux-x64',
        ext: b,
        filename: `linux-x64.${b}`,
      });
    }
  }
  return found;
}

test('the release tag becomes the desktop product version before bundling', () => {
  const runnable = stripComments(workflow);
  const sync = runnable.indexOf('node src/praisonai-desktop/tools/set-release-version.mjs');
  const build = runnable.indexOf('cargo tauri build');
  assert.notEqual(sync, -1, 'the release never writes its tag into tauri.conf.json');
  assert.ok(sync < build, 'the desktop version is updated after the bundle is built');

  const linuxSection = runnable.slice(runnable.indexOf('build-linux:'));
  const linuxSync = linuxSection.indexOf('node src/praisonai-desktop/tools/set-release-version.mjs');
  const linuxBuild = linuxSection.indexOf('cargo tauri build');
  assert.notEqual(linuxSync, -1, 'build-linux never writes its tag into tauri.conf.json');
  assert.ok(linuxSync < linuxBuild, 'build-linux updates version after building');

  assert.equal(releaseVersion('v4.7.3'), '4.7.3');
  assert.equal(releaseVersion('4.8.0-rc.1'), '4.8.0-rc.1');
  assert.throws(() => releaseVersion('latest'), /not a semantic version/);
  assert.throws(() => releaseVersion('1.2.3-01'), /not a semantic version/);
});

test('the packaged About view reads the same Tauri version', () => {
  const start = ui.indexOf('{ key: "version", section: "about"');
  const end = ui.indexOf('{ key: "engine_status"', start);
  const desktopVersion = ui.slice(start, end);
  assert.match(ui,
               /__PRAISONAI_DESKTOP_VERSION__\s*=\s*await\s+window\.__TAURI__\.app\.getVersion\(\)/,
               'the UI does not assign the version embedded by Tauri to the About value');
  assert.match(desktopVersion, /__PRAISONAI_DESKTOP_VERSION__/,
               'About does not use the version returned by Tauri');
  assert.doesNotMatch(desktopVersion, /0\.1\.0/, 'About still hardcodes the development version');
  assert.ok(ui.includes('label: "PraisonAI Agents"'),
            'About does not distinguish the agents package from the desktop shell');
});

test('the Windows release fails if its embedded version drifts', () => {
  const start = workflow.indexOf('The Windows binary must carry the release version');
  const end = workflow.indexOf('The macOS bundle must carry a valid signature', start);
  const gate = workflow.slice(start, end);
  assert.match(gate, /VersionInfo/, 'the release never reads the binary version resource');
  assert.match(gate, /ProductVersion/, 'the release does not verify ProductVersion');
  assert.match(gate, /FileVersion/, 'the release does not verify FileVersion');
  assert.match(gate, /\$version\.ProductVersion\s+-ne\s+\$expected/,
               'ProductVersion is not compared with the release version');
  assert.match(gate, /\[version\]\$version\.FileVersion|\$got\s*=\s*\[version\]/,
               'FileVersion is not parsed as a version before comparison');
  assert.ok(!/\+\s*'\.0'/.test(gate),
            'the gate still appends ".0" and compares the string literally');
  assert.ok(start > workflow.indexOf('cargo tauri build'), 'the binary is checked before it exists');
  assert.ok(start < workflow.indexOf('gh release upload'), 'the binary is checked after upload');
});

test('every primary platform asset anyone can run this on is built', () => {
  const filenames = deliverables().map((d) => d.filename);
  for (const required of [
    'macos-apple-silicon.dmg',
    'macos-intel.dmg',
    'windows-x64-setup.exe',
    'linux-x64.deb',
    'linux-x64.rpm',
  ]) {
    assert.ok(filenames.includes(required), `the release does not build ${required}: ${filenames}`);
  }
});

test('every bundle the workflow asks for is one the config declares', () => {
  const declared = config.bundle.targets;
  for (const { bundles, filename } of deliverables()) {
    for (const bundle of bundles) {
      assert.ok(declared.includes(bundle),
                `${filename} builds "${bundle}", which tauri.conf.json does not list: ${declared}`);
    }
  }
});

test('the config declares all required desktop bundle targets including macOS and rpm', () => {
  for (const bundle of ['app', 'dmg', 'nsis', 'deb', 'rpm']) {
    assert.ok(config.bundle.targets.includes(bundle), `lost the ${bundle} target`);
  }
  assert.ok(Array.isArray(config.bundle.linux?.rpm?.depends) &&
            config.bundle.linux.rpm.depends.length > 0,
            'tauri.conf.json must declare bundle.linux.rpm.depends');
});

test('an icon exists for every platform that needs a distinct format', () => {
  const icons = config.bundle.icon.join(' ');
  assert.match(icons, /\.ico/, 'no Windows icon; the Windows build cannot compile');
  assert.match(icons, /\.icns/, 'no macOS icon');
  assert.match(icons, /\.png/, 'no PNG set; Linux installs those into hicolor');
});

test('the install instructions name every primary filename the workflow produces', () => {
  for (const { filename } of deliverables()) {
    assert.ok(install.includes(filename),
              `INSTALL.md never mentions ${filename}, so nobody knows to download it`);
  }
});

test('the completeness check covers exactly what the workflow builds', () => {
  const checked = /for want in ([^\n;]+); do/.exec(workflow);
  assert.ok(checked, 'the release no longer verifies that assets were attached');
  const names = checked[1].trim().split(/\s+/);
  assert.deepEqual(names.sort(), deliverables().map((d) => d.filename).sort());
});

test('a build that produces no bundle fails instead of uploading nothing', () => {
  const start = workflow.indexOf('Name the artifact for the platform');
  assert.notEqual(start, -1, 'the artifact-naming step is gone');
  const step = workflow.slice(start, workflow.indexOf('Attach it to the release'));
  assert.match(step, /if \[ -z "\$found" \]/, 'nothing checks whether a bundle was produced');
  assert.match(step, /exit 1/, 'an empty bundle directory does not fail the job');

  const linuxStart = workflow.indexOf('Name the Linux artifacts');
  assert.notEqual(linuxStart, -1, 'the Linux artifact-naming step is gone');
  const linuxStep = workflow.slice(linuxStart, workflow.indexOf('Attach Linux artifacts to the release'));
  assert.match(linuxStep, /if \[ -z "\$found" \]/, 'Linux naming does not check whether a bundle was produced');
  assert.match(linuxStep, /exit 1/, 'an empty Linux bundle directory does not fail the job');
});

test('both Linux CI and Linux release install webkit, ayatana tray, and ALSA audio libraries', () => {
  const runnableRelease = stripComments(workflow);
  const linuxRelease = runnableRelease.slice(
    runnableRelease.indexOf('build-linux:'),
    runnableRelease.indexOf('verify:'),
  );
  for (const pkg of [
    'libwebkit2gtk-4.1-dev',
    'libayatana-appindicator3-dev',
    'libasound2-dev',
    'pkg-config',
    'librsvg2-dev',
    'rpm',
  ]) {
    assert.ok(linuxRelease.includes(pkg), `Linux release build is missing ${pkg}`);
  }
  assert.doesNotMatch(linuxRelease, /\bsudo\s+apt-get\b/,
                      'debian:12 container runs as root and must not invoke sudo apt-get');

  const runnableCi = stripComments(ci);
  const linuxCi = runnableCi.slice(runnableCi.indexOf('Install the Linux build dependencies'));
  for (const pkg of [
    'libwebkit2gtk-4.1-dev',
    'libayatana-appindicator3-dev',
    'libasound2-dev',
    'pkg-config',
    'librsvg2-dev',
  ]) {
    assert.ok(linuxCi.includes(pkg), `desktop.yml shell job is missing ${pkg}`);
  }
});

test('no build runs on a retired or deprecating runner image', () => {
  const RETIRED = ['macos-11', 'macos-12', 'macos-13', 'macos-14',
                   'ubuntu-18.04', 'ubuntu-20.04', 'ubuntu-22.04', 'windows-2019'];
  for (const file of [stripComments(workflow), stripComments(ci)]) {
    for (const image of RETIRED) {
      const used = new RegExp(`(?:runner|runs-on|os):\\s*\\[?[^\\n]*\\b${image}\\b`);
      assert.ok(!used.test(file),
                `${image} is retired or deprecating; jobs on it fail or never schedule`);
    }
  }
});

test('every platform the app ships on is still built', () => {
  const runnable = stripComments(workflow);
  assert.match(runnable, /runner:\s*macos-15\b/, 'no Apple-silicon build');
  assert.match(runnable, /runner:\s*macos-15-intel\b/, 'no Intel Mac build');
  assert.match(runnable, /runner:\s*windows-latest\b/, 'no Windows build');
  assert.match(runnable, /runs-on:\s*ubuntu-latest\b[\s\S]*?container:\s*debian:12\b/,
               'no Debian 12 containerized Linux build');
});

test('the Linux build container enforces the Debian 12 (glibc 2.36) floor', () => {
  const runnable = stripComments(workflow);
  assert.match(runnable, /container:\s*debian:12\b/,
               'Linux release must build inside debian:12 to guarantee glibc 2.36 floor');
  assert.ok(install.includes('Debian 12') && install.includes('2.36'),
            'INSTALL.md must document the Debian 12 / glibc 2.36 compatibility floor');
});

test('the macOS window overlay repeats the base window faithfully', () => {
  const overlay = JSON.parse(
    readFileSync(new URL('src/praisonai-desktop/src-tauri/tauri.macos.conf.json', root), 'utf8'));
  const base = config.app.windows[0];
  const mac = overlay.app.windows[0];
  for (const key of Object.keys(base)) {
    assert.deepEqual(mac[key], base[key],
                     `tauri.macos.conf.json disagrees about "${key}"`);
  }
  assert.equal(mac.titleBarStyle, 'Overlay');
  assert.equal(mac.hiddenTitle, true);
});

test('the macOS bundle is configured to be signed with ad-hoc fallback "-"', () => {
  const mac = config.bundle.macOS;
  assert.ok(mac, 'no macOS bundle config at all');
  assert.equal(mac.signingIdentity, '-',
               'the macOS bundle must keep the ad-hoc signing identity "-" for local/unsigned builds');
});

test('the release build verifies the signature before uploading', () => {
  const runnable = stripComments(workflow);
  assert.match(runnable, /codesign\s+--verify\s+--deep\s+--strict/,
               'nothing checks the signature before the bundle is attached');
  assert.ok(runnable.indexOf('codesign --verify') < runnable.indexOf('gh release upload'),
            'the signature is verified after upload, which is too late');

  const stepStart = runnable.lastIndexOf('- name:',
                                         runnable.indexOf('codesign --verify'));
  const nextStep = runnable.indexOf('\n      - name:', stepStart + 1);
  const gate = runnable.slice(stepStart, nextStep === -1 ? undefined : nextStep);
  assert.match(gate, /if:\s*runner\.os\s*==\s*'macOS'/,
               'the signature-verification step is not scoped to macOS runners');
});

test('the signature gate reads the DMG, not the app beside it', () => {
  const runnable = stripComments(workflow);
  const gate = runnable.slice(runnable.indexOf('must carry a valid signature'),
                              runnable.indexOf('Notarize, staple, and sign'));
  assert.ok(gate, 'the signature gate is gone');
  assert.match(gate, /hdiutil attach/, 'the gate does not open the DMG');
  assert.match(gate, /-name '\*\.dmg'/, 'the gate does not look for a .dmg');
  assert.ok(!/-name '\*\.app' -print -quit"?\s*\)?\s*$/m.test(
              gate.split('hdiutil attach')[0]),
            'the gate looks for a .app before mounting');
  assert.match(gate, /hdiutil detach/, 'the gate never unmounts the DMG');
});

test('macOS notarization staples before repacking and signing the updater archive', () => {
  const runnable = stripComments(workflow);
  const start = runnable.indexOf('Notarize, staple, and sign post-staple macOS updater archive');
  const end = runnable.indexOf('Clean up ephemeral macOS keychain', start);
  const step = runnable.slice(start, end);
  assert.ok(start !== -1 && end > start, 'post-staple notarization step is missing');

  const notary = step.indexOf('xcrun notarytool submit');
  const staple = step.indexOf('xcrun stapler staple');
  const assess = step.indexOf('spctl --assess');
  const repack = step.indexOf('.app.tar.gz');
  const signer = step.indexOf('cargo tauri signer sign');

  assert.notEqual(notary, -1, 'missing xcrun notarytool submit');
  assert.notEqual(staple, -1, 'missing xcrun stapler staple');
  assert.notEqual(assess, -1, 'missing spctl --assess');
  assert.notEqual(repack, -1, 'missing post-staple .app.tar.gz repack');
  assert.notEqual(signer, -1, 'missing cargo tauri signer sign');
  assert.ok(notary < staple, 'stapling must run after notarytool submit --wait');
  assert.ok(staple < repack, 'updater .app.tar.gz must be repacked AFTER xcrun stapler staple');
  assert.ok(repack < signer, 'tauri signer sign must run on the post-staple .app.tar.gz');
});

test('Windows NSIS clean uninstall hook is wired, silent-safe, and upgrade-safe', () => {
  assert.equal(config.bundle.windows?.nsis?.installerHooks, 'nsis/hooks.nsh',
               'tauri.conf.json must wire bundle.windows.nsis.installerHooks');
  assert.match(nsisHooks, /!macro\s+NSIS_HOOK_POSTUNINSTALL/, 'missing NSIS_HOOK_POSTUNINSTALL macro');
  assert.match(nsisHooks, /\bIfSilent\s+praisonai_skip_data_cleanup\b/,
               'uninstall hook must skip prompts in silent (/S) mode');
  assert.match(nsisHooks, /StrCmp\s+\$UpdateMode\s+"1"\s+praisonai_skip_data_cleanup/,
               'uninstall hook must skip data cleanup prompt during interactive upgrades ($UpdateMode == 1)');
  assert.ok(
    nsisHooks.indexOf('IfSilent praisonai_skip_data_cleanup') <
      nsisHooks.indexOf('StrCmp $UpdateMode "1" praisonai_skip_data_cleanup') &&
      nsisHooks.indexOf('StrCmp $UpdateMode "1" praisonai_skip_data_cleanup') <
      nsisHooks.indexOf('MessageBox'),
    '$UpdateMode guard must run after IfSilent and before the MessageBox prompt',
  );
  assert.match(nsisHooks, /MessageBox\s+MB_YESNO\|MB_ICONQUESTION/, 'missing optional MessageBox prompt');
  assert.match(nsisHooks, /\$APPDATA\\PraisonAI/, 'uninstall hook must target $APPDATA\\PraisonAI');
});

test('macOS Info.plist carries all five required usage descriptions', () => {
  for (const key of [
    'NSScreenCaptureUsageDescription',
    'NSAccessibilityUsageDescription',
    'NSAudioCaptureUsageDescription',
    'NSMicrophoneUsageDescription',
    'NSAppleEventsUsageDescription',
  ]) {
    assert.ok(infoPlist.includes(`<key>${key}</key>`), `Info.plist missing ${key}`);
  }
});

test('release workflow enforces channel input, binary size gate, Azure signing, atomic latest.json, and taps', () => {
  const runnable = stripComments(workflow);
  assert.match(runnable, /channel:\s*[\s\S]*?options:\s*[\s\S]*?- stable[\s\S]*?- beta[\s\S]*?- canary/,
               'workflow_dispatch must offer stable/beta/canary channel choice');
  assert.match(runnable, /limit=9437184/, 'missing 9.0 MiB stripped binary size gate');
  assert.match(runnable, /trusted-signing-cli/, 'missing conditional Azure Artifact Signing step');
  assert.match(runnable, /latest\.json\.tmp[\s\S]*?renameSync\(tmp,\s*out\)/,
               'verify must write latest.json atomically');
  assert.match(runnable, /homebrew-cask:\s*[\s\S]*?needs:\s*verify/,
               'missing conditional post-verify homebrew-cask job');
  assert.match(runnable, /winget:\s*[\s\S]*?needs:\s*verify/,
               'missing conditional post-verify winget job');
  assert.ok(install.includes('Smart App Control'),
            'INSTALL.md must document Windows 11 Smart App Control status');
  assert.ok(install.includes('AppImage') && install.includes('Wayland'),
            'INSTALL.md must document opt-in AppImage and GNOME Wayland Tier-2 notes');
});

test('the macOS overlay does not drop the bundle configuration', () => {
  const overlay = JSON.parse(
    readFileSync(new URL('src/praisonai-desktop/src-tauri/tauri.macos.conf.json', root), 'utf8'));
  if (overlay.bundle) {
    assert.ok(overlay.bundle.macOS?.signingIdentity,
              'the overlay defines bundle but omits signingIdentity, which replaces it away');
  }
});

test('the Windows version gate compares components, not the literal string', () => {
  const runnable = stripComments(workflow);
  const gate = runnable.slice(runnable.indexOf('must carry the release version'),
                              runnable.indexOf('must carry a valid signature'));
  assert.ok(gate, 'the Windows version gate is gone');
  assert.ok(!/\+ '\.0'/.test(gate),
            'the gate still appends ".0" and compares the string literally');
  assert.match(gate, /\$got\.Major|\[version\]/,
               'the gate does not compare version components');
  assert.match(gate, /ProductVersion/,
               'the gate no longer checks ProductVersion');
});

test('build-linux sets defaults.run.shell to bash for the Debian 12 container', () => {
  const runnable = stripComments(workflow);
  const linuxJob = runnable.slice(
    runnable.indexOf('build-linux:'),
    runnable.indexOf('verify:'),
  );
  const header = linuxJob.slice(0, linuxJob.indexOf('steps:'));
  assert.match(
    header,
    /defaults:\s*\n\s+run:\s*\n\s+shell:\s*bash\b/,
    'build-linux must set defaults.run.shell: bash so Debian 12 does not run pipefail/arrays under dash',
  );
});

test('Windows signing runs via Tauri signCommand before NSIS packing and verifies both binaries', () => {
  const runnable = stripComments(workflow);
  const buildJob = runnable.slice(
    runnable.indexOf('jobs:'),
    runnable.indexOf('build-linux:'),
  );

  const configStep = buildJob.indexOf('Configure Windows Azure Artifact Signing');
  const buildStep = buildJob.indexOf('Build the bundle');
  const verifyStep = buildJob.indexOf('Verify Windows Authenticode signatures');
  const uploadStep = buildJob.indexOf('Attach it to the release');

  assert.notEqual(configStep, -1, 'missing pre-build Windows signing configuration step');
  assert.notEqual(buildStep, -1, 'missing Build the bundle step');
  assert.notEqual(verifyStep, -1, 'missing post-build Windows Authenticode verification step');
  assert.ok(configStep < buildStep, 'Windows signing must be configured before cargo tauri build');
  assert.ok(buildStep < verifyStep, 'Windows Authenticode verification must run after build');
  assert.ok(verifyStep < uploadStep, 'Windows Authenticode verification must run before release upload');

  const configBlock = buildJob.slice(configStep, buildStep);
  assert.match(configBlock, /signCommand/,
               'Windows signing must configure Tauri bundle.windows.signCommand');
  assert.match(configBlock, /trusted-signing-cli/,
               'Windows signing wrapper must invoke trusted-signing-cli');
  assert.match(configBlock, /%1/,
               'Windows signCommand must pass %1 placeholder for each Tauri artifact');
  assert.match(configBlock, /WINDOWS_TAURI_SIGN_CONFIG/,
               'pre-build step must export WINDOWS_TAURI_SIGN_CONFIG');

  const buildBlock = buildJob.slice(buildStep, buildJob.indexOf('Check stripped release binary size'));
  assert.match(buildBlock, /--config "\$WINDOWS_TAURI_SIGN_CONFIG"/,
               'cargo tauri build must pass --config "$WINDOWS_TAURI_SIGN_CONFIG" when signing is enabled');
  assert.match(buildBlock, /AZURE_SIGNING_ENDPOINT:/,
               'Build the bundle must expose Azure signing env vars to Tauri signCommand');

  const verifyBlock = buildJob.slice(verifyStep, buildJob.indexOf('The macOS bundle must carry a valid signature'));
  assert.match(verifyBlock, /Get-AuthenticodeSignature/,
               'Windows verification step must check Authenticode signatures');
  assert.match(verifyBlock, /praisonai-desktop\.exe/,
               'Windows verification must check the application executable');
  assert.match(verifyBlock, /bundle\/nsis/,
               'Windows verification must check the NSIS setup installer');
  assert.match(verifyBlock, /Status\s+-ne\s+'Valid'/,
               'Windows verification must fail if Authenticode Status is not Valid');
});

test('verify requires both build and build-linux to succeed instead of running with if: always()', () => {
  const runnable = stripComments(workflow);
  const verifyJob = runnable.slice(
    runnable.indexOf('\n  verify:'),
    runnable.indexOf('\n  homebrew-cask:'),
  );
  assert.ok(verifyJob.length > 0, 'verify job is missing');
  const header = verifyJob.slice(0, verifyJob.indexOf('steps:'));
  assert.doesNotMatch(header, /\bif:\s*always\(\)/,
                      'verify must not use if: always() and risk publishing stale release assets');
  assert.match(header, /needs\.build\.result\s*==\s*'success'/,
               'verify job condition must require needs.build.result == success');
  assert.match(header, /needs\.build-linux\.result\s*==\s*'success'/,
               'verify job condition must require needs.build-linux.result == success');

  const guardEnd = verifyJob.indexOf('Check every platform produced an asset');
  assert.notEqual(guardEnd, -1, 'missing asset check step in verify');
  const guardStep = verifyJob.slice(verifyJob.indexOf('steps:'), guardEnd);
  assert.match(guardStep, /BUILD_RESULT:\s*\$\{\{\s*needs\.build\.result\s*\}\}/,
               'verify must expose needs.build.result to the upstream guard step');
  assert.match(guardStep, /BUILD_LINUX_RESULT:\s*\$\{\{\s*needs\.build-linux\.result\s*\}\}/,
               'verify must expose needs.build-linux.result to the upstream guard step');
  assert.match(guardStep, /"\$BUILD_RESULT"\s*!=\s*"success"/,
               'verify guard step must fail when BUILD_RESULT is not success');
  assert.match(guardStep, /"\$BUILD_LINUX_RESULT"\s*!=\s*"success"/,
               'verify guard step must fail when BUILD_LINUX_RESULT is not success');
});

test('verify matches exact tag-qualified asset filenames so .sig or stale assets cannot satisfy checks', () => {
  const runnable = stripComments(workflow);
  const verifyJob = runnable.slice(
    runnable.indexOf('\n  verify:'),
    runnable.indexOf('\n  homebrew-cask:'),
  );
  const checkStep = verifyJob.slice(
    verifyJob.indexOf('Check every platform produced an asset'),
    verifyJob.indexOf('Emit atomic latest.json'),
  );
  assert.match(checkStep, /grep\s+-Fxq\s+--\s+"PraisonAI-\$\{TAG\}-\$\{want\}"/,
               'verify must use line-anchored fixed-string grep -Fxq with PraisonAI-${TAG}-${want}');
  assert.doesNotMatch(checkStep, /grep\s+-q\s+--\s+"\$want"/,
                      'verify must not use unanchored grep -q -- "$want" which matches .sig and stale versions');
});

test('verify latest.json emits linux-x86_64-deb, linux-x86_64-rpm, and windows-x86_64-nsis entries', () => {
  const runnable = stripComments(workflow);
  const verifyJob = runnable.slice(
    runnable.indexOf('\n  verify:'),
    runnable.indexOf('\n  homebrew-cask:'),
  );
  const manifestStep = verifyJob.slice(verifyJob.indexOf('Emit atomic latest.json'));
  assert.match(manifestStep, /\['linux-x86_64',\s*`PraisonAI-\$\{tag\}-linux-x64\.deb`\]/,
               'latest.json must keep linux-x86_64 pointing to the .deb artifact');
  assert.match(manifestStep, /\['linux-x86_64-deb',\s*`PraisonAI-\$\{tag\}-linux-x64\.deb`\]/,
               'latest.json must emit linux-x86_64-deb pointing to the .deb artifact');
  assert.match(manifestStep, /\['linux-x86_64-rpm',\s*`PraisonAI-\$\{tag\}-linux-x64\.rpm`\]/,
               'latest.json must emit linux-x86_64-rpm pointing to the .rpm artifact');
  assert.match(manifestStep, /\['windows-x86_64',\s*`PraisonAI-\$\{tag\}-windows-x64-setup\.exe`\]/,
               'latest.json must keep windows-x86_64 pointing to the NSIS installer');
  assert.match(manifestStep, /\['windows-x86_64-nsis',\s*`PraisonAI-\$\{tag\}-windows-x64-setup\.exe`\]/,
               'latest.json must emit windows-x86_64-nsis pointing to the NSIS installer');
  assert.match(manifestStep, /missingKeys\.length\s*>\s*0[\s\S]*?process\.exit\(1\)/,
               'latest.json generation must fail if any expected signed platform signature is missing');
});

test('macOS post-staple updater tar sets COPYFILE_DISABLE=1', () => {
  const runnable = stripComments(workflow);
  const start = runnable.indexOf('Notarize, staple, and sign post-staple macOS updater archive');
  const end = runnable.indexOf('Clean up ephemeral macOS keychain', start);
  const step = runnable.slice(start, end);
  assert.match(step, /COPYFILE_DISABLE=1\s+tar\s+-C\s+"\$\(dirname "\$app"\)"\s+-czf\s+"\$updater_archive"/,
               'macOS post-staple tar must set COPYFILE_DISABLE=1 to prevent AppleDouble ._ entries');
});

test('winget job installs wingetcreate before invoking wingetcreate update', () => {
  const runnable = stripComments(workflow);
  const wingetJob = runnable.slice(runnable.indexOf('\n  winget:'));
  assert.ok(wingetJob.length > 0, 'winget job is missing');
  const checkCmd = wingetJob.indexOf('Get-Command wingetcreate');
  const downloadCmd = wingetJob.indexOf('https://aka.ms/wingetcreate/latest');
  const invokeCmd = wingetJob.indexOf('& $wingetcreate update');
  assert.notEqual(checkCmd, -1, 'winget job must check whether wingetcreate is installed');
  assert.notEqual(downloadCmd, -1, 'winget job must download wingetcreate from https://aka.ms/wingetcreate/latest');
  assert.match(wingetJob, /RUNNER_TEMP[\s\S]*?wingetcreate\.exe/,
               'winget job must download wingetcreate.exe into RUNNER_TEMP');
  assert.notEqual(invokeCmd, -1, 'winget job must invoke the resolved/downloaded wingetcreate executable');
  assert.ok(checkCmd < downloadCmd && downloadCmd < invokeCmd,
            'winget job must check and install wingetcreate before invoking update');
});

test('tauri.conf.json defines plugins.updater for release auto-updates', () => {
  const updater = config.plugins?.updater;
  assert.ok(updater && typeof updater === 'object',
            'tauri.conf.json must define plugins.updater');
  assert.ok(Array.isArray(updater.endpoints),
            'tauri.conf.json plugins.updater.endpoints must be an array');
  assert.equal(typeof updater.pubkey, 'string',
               'tauri.conf.json plugins.updater.pubkey must be a string');
});

test('every gh release upload passes --repo "$GITHUB_REPOSITORY" for container builds without .git', () => {
  const runnable = stripComments(workflow);
  const uploadLines = runnable
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.startsWith('gh release upload '));
  assert.ok(uploadLines.length >= 3,
            `expected at least 3 gh release upload lines, found ${uploadLines.length}`);
  for (const line of uploadLines) {
    assert.match(line, /--repo\s+"\$GITHUB_REPOSITORY"/,
                 `gh release upload must pass --repo "$GITHUB_REPOSITORY": ${line}`);
  }
});

test('homebrew-cask job updates Casks/praisonai.rb safely for stable releases only', () => {
  const runnable = stripComments(workflow);
  const start = runnable.indexOf('\n  homebrew-cask:');
  const end = runnable.indexOf('\n  winget:', start);
  assert.notEqual(start, -1, 'homebrew-cask job is missing');
  assert.notEqual(end, -1, 'winget job delimiter is missing after homebrew-cask');
  const caskJob = runnable.slice(start, end);
  assert.match(caskJob, /!github\.event\.release\.prerelease/,
               'homebrew-cask must skip GitHub prereleases');
  assert.match(caskJob, /Skipping prerelease/,
               'homebrew-cask must skip prerelease semver tags');
  assert.match(caskJob, /Skipping older release/,
               'homebrew-cask must refuse downgrading a newer tap version');
  assert.match(caskJob, /echo "::add-mask::\$\{auth_b64\}"/,
               'homebrew-cask must mask derived base64 auth header');
  assert.match(caskJob, /HOMEBREW_TAP_DEPLOY_KEY:.*secrets\.HOMEBREW_TAP_DEPLOY_KEY/,
               'homebrew-cask must support repo-scoped HOMEBREW_TAP_DEPLOY_KEY SSH deploy key');
  assert.match(caskJob, /StrictHostKeyChecking=yes/,
               'homebrew-cask SSH deploy key auth must enforce StrictHostKeyChecking=yes');
  assert.match(caskJob, /HOMEBREW_TAP_REPO:.*MervinPraison\/homebrew-tap/,
               'homebrew-cask must default HOMEBREW_TAP_REPO to MervinPraison/homebrew-tap');
  assert.match(caskJob, /\$\{tag_prefix\}#\{version\}\/PraisonAI-\$\{tag_prefix\}#\{version\}-macos-#\{arch\}\.dmg/,
               'homebrew-cask URL must preserve original tag prefix');
  assert.match(caskJob, /~\/Library\/Application Support\/PraisonAI/,
               'homebrew-cask zap must clean up ~/Library/Application Support/PraisonAI');
  assert.match(caskJob, /binary "#\{appdir\}\/PraisonAI\.app\/Contents\/MacOS\/praisonai-desktop"/,
               'homebrew-cask must expose the praisonai-desktop CLI binary symlink');
  assert.match(caskJob, /depends_on macos: :ventura/,
               'homebrew-cask must use symbol syntax depends_on macos: :ventura (string comparison is deprecated)');
  assert.doesNotMatch(caskJob, /depends_on macos:\s*">=/,
                      'homebrew-cask must not use deprecated string comparison format for depends_on macos');
  assert.match(caskJob, /Casks\/praisonai\.rb/,
               'homebrew-cask must write Casks/praisonai.rb');
  assert.match(caskJob, /git commit -m "chore\(cask\): bump praisonai to \$\{TAG\}"/,
               'homebrew-cask must commit updated cask version');
  assert.match(caskJob, /push origin HEAD:main/,
               'homebrew-cask must push updated cask to main');
  assert.doesNotMatch(caskJob, /https:\/\/[^"\s]*\$\{?HOMEBREW_TAP_TOKEN/,
                      'homebrew-cask must not embed HOMEBREW_TAP_TOKEN directly in git remote URLs');
  assert.ok(install.includes('brew install --cask mervinpraison/tap/praisonai'),
            'INSTALL.md must document the Homebrew Cask install command');
});

function rfc7396Merge(target, patch) {
  if (patch === null || typeof patch !== 'object' || Array.isArray(patch)) {
    return patch;
  }
  const base =
    target !== null && typeof target === 'object' && !Array.isArray(target)
      ? { ...target }
      : {};
  for (const [key, value] of Object.entries(patch)) {
    if (value === null) {
      delete base[key];
    } else {
      base[key] = rfc7396Merge(base[key], value);
    }
  }
  return base;
}

function walkFiles(absPath) {
  const st = statSync(absPath);
  if (!st.isDirectory()) return [absPath];
  const out = [];
  for (const entry of readdirSync(absPath, { withFileTypes: true })) {
    out.push(...walkFiles(join(absPath, entry.name)));
  }
  return out;
}

function resolveBundleResources(tauriDir, resources) {
  assert.ok(
    resources && typeof resources === 'object' && !Array.isArray(resources),
    'bundle.resources must be an object map',
  );
  const resolved = [];
  for (const [src, dest] of Object.entries(resources)) {
    assert.ok(!src.includes('*'), `unexpected wildcard resource pattern: ${src}`);
    const abs = resolve(tauriDir, src);
    const st = statSync(abs);
    if (st.isDirectory()) {
      for (const file of walkFiles(abs)) {
        const rel = join(dest, relative(abs, file)).replace(/\\/g, '/');
        resolved.push(rel);
      }
    } else {
      resolved.push(dest.replace(/\\/g, '/'));
    }
  }
  return resolved.sort();
}

const EXCLUDED_FROM_BUNDLE =
  /(^|\/)(tests?|__pycache__|\.pytest_cache|media-output)\/|(^|\/)(test_[^/]+\.py|e2e_[^/]+\.py|verify_[^/]+\.py|[^/]+\.(test|spec)\.[cm]?[jt]sx?|[^/]+_test\.py|[^/]+\.pyc|knowledge\.db)$/i;

test('tauri.windows.conf.json overlays only the Windows CLI shim without re-bundling ../engine', () => {
  const winConf = JSON.parse(
    readFileSync(new URL('src/praisonai-desktop/src-tauri/tauri.windows.conf.json', root), 'utf8'));
  assert.equal(winConf.$schema, 'https://schema.tauri.app/config/2',
               'tauri.windows.conf.json must declare the Tauri v2 $schema');
  const resources = winConf.bundle?.resources;
  assert.ok(resources && typeof resources === 'object' && !Array.isArray(resources),
            'tauri.windows.conf.json bundle.resources must be an object map');
  assert.equal(resources['../engine'], undefined,
               'tauri.windows.conf.json must not map the whole "../engine" directory (bundles tests)');
  assert.equal(resources['bin/praisonai-desktop.cmd'], 'bin/praisonai-desktop.cmd',
               'tauri.windows.conf.json must bundle bin/praisonai-desktop.cmd');
});

test('desktop installers exclude tests, e2e scripts, and caches while keeping all runtime engine files', () => {
  const tauriDir = fileURLToPath(new URL('src/praisonai-desktop/src-tauri/', root));
  const engineDir = fileURLToPath(new URL('src/praisonai-desktop/engine/', root));
  const uiDir = fileURLToPath(new URL('src/praisonai-desktop/ui/', root));
  const macConf = JSON.parse(
    readFileSync(new URL('src/praisonai-desktop/src-tauri/tauri.macos.conf.json', root), 'utf8'));
  const winConf = JSON.parse(
    readFileSync(new URL('src/praisonai-desktop/src-tauri/tauri.windows.conf.json', root), 'utf8'));

  // Every non-test, non-ephemeral runtime file on disk under engine/ must be bundled.
  const expectedRuntimeEngine = walkFiles(engineDir)
    .map((file) => `engine/${relative(engineDir, file).replace(/\\/g, '/')}`)
    .filter((rel) => !EXCLUDED_FROM_BUNDLE.test(rel) && rel !== 'engine/desktop_version.txt')
    .sort();
  for (const required of [
    'engine/server.py',
    'engine/cli.py',
    'engine/client.py',
    'engine/floors.json',
    'engine/bots.py',
    'engine/computer.py',
    'engine/knowledge.py',
    'engine/media.py',
    'engine/private_file.py',
    'engine/studio.py',
    'engine/training.py',
  ]) {
    assert.ok(expectedRuntimeEngine.includes(required), `missing expected runtime file ${required}`);
  }

  const platforms = [
    ['base/linux', config],
    ['macos', rfc7396Merge(config, macConf)],
    ['windows', rfc7396Merge(config, winConf)],
  ];
  for (const [name, merged] of platforms) {
    const resMap = merged.bundle?.resources;
    assert.equal(resMap?.['../engine'], undefined,
                 `${name} bundle.resources must not map the whole "../engine" directory`);
    const resolved = resolveBundleResources(tauriDir, resMap);
    const leaked = resolved.filter((rel) => EXCLUDED_FROM_BUNDLE.test(rel));
    assert.deepEqual(leaked, [], `${name} installer leaks test/dev files: ${leaked.join(', ')}`);
    for (const runtimeFile of expectedRuntimeEngine) {
      assert.ok(resolved.includes(runtimeFile),
                `${name} installer is missing runtime file ${runtimeFile}`);
    }
    if (name === 'windows') {
      assert.ok(resolved.includes('bin/praisonai-desktop.cmd'),
                'windows merged resources must include bin/praisonai-desktop.cmd');
    }
  }

  // frontendDist (../ui) must also remain free of test files.
  const uiFiles = walkFiles(uiDir).map((file) => relative(uiDir, file).replace(/\\/g, '/'));
  const leakedUi = uiFiles.filter((rel) => EXCLUDED_FROM_BUNDLE.test(rel));
  assert.deepEqual(leakedUi, [], `frontendDist (ui/) contains test files: ${leakedUi.join(', ')}`);
});

test('Windows CLI shim hardens CWD PATH lookup, skips WindowsApps stub, and reads desktop_version.txt', () => {
  const cmd = readFileSync(
    new URL('src/praisonai-desktop/src-tauri/bin/praisonai-desktop.cmd', root), 'utf8');
  assert.match(cmd, /set\s+"NoDefaultCurrentDirectoryInExePath=1"/,
               'praisonai-desktop.cmd must set NoDefaultCurrentDirectoryInExePath=1 to prevent CWD hijack');
  assert.match(cmd, /WindowsApps/,
               'praisonai-desktop.cmd must skip Microsoft\\WindowsApps Python alias stubs');
  assert.match(cmd, /desktop_version\.txt/,
               'praisonai-desktop.cmd must read engine\\desktop_version.txt');
});

test('Windows NSIS hooks register PATH safely with CreateSubKey, escaped $$ vars, and native SendMessage', () => {
  assert.match(nsisHooks, /!macro\s+NSIS_HOOK_POSTINSTALL/,
               'hooks.nsh must define NSIS_HOOK_POSTINSTALL');
  assert.match(nsisHooks, /CreateSubKey\('Environment'\)/,
               'NSIS_HOOK_POSTINSTALL must use CreateSubKey so fresh profiles without HKCU\\Environment work');
  assert.match(nsisHooks, /\$\$b=\$\$env:PRAISONAI_BIN_DIR/,
               'hooks.nsh must escape PowerShell $ variables as $$ for makensis');
  assert.match(nsisHooks, /SendMessage\s+0xffff\s+0x1a\s+0\s+"STR:Environment"\s+\/TIMEOUT=5000/,
               'hooks.nsh must broadcast WM_SETTINGCHANGE with native SendMessage 0xffff 0x1a');
  // Ensure no unescaped PowerShell $var remains inside the PowerShell command lines.
  for (const line of nsisHooks.split('\n')) {
    if (line.includes('powershell.exe')) {
      const stripped = line.replace(/\$\$/g, '');
      assert.doesNotMatch(stripped, /\$[A-Za-z_]/,
                          `unescaped PowerShell variable found in NSIS hook line: ${line}`);
    }
  }
});

test('tools/set-release-version.mjs stamps engine/desktop_version.txt', () => {
  const toolSrc = readFileSync(
    new URL('src/praisonai-desktop/tools/set-release-version.mjs', root), 'utf8');
  assert.match(toolSrc, /desktop_version\.txt/,
               'set-release-version.mjs must reference desktop_version.txt');

  const dir = mkdtempSync(join(tmpdir(), 'praisonai-ver-'));
  try {
    const cfgPath = join(dir, 'tauri.conf.json');
    const verPath = join(dir, 'desktop_version.txt');
    writeFileSync(cfgPath, JSON.stringify({ version: '0.1.0' }, null, 2));
    const version = setReleaseVersion('v4.9.1', cfgPath, verPath);
    assert.equal(version, '4.9.1');
    assert.equal(JSON.parse(readFileSync(cfgPath, 'utf8')).version, '4.9.1');
    assert.equal(readFileSync(verPath, 'utf8').trim(), '4.9.1');

    // Also exercise the tag-only CLI invocation used by the release workflow
    // inside a temporary copy of the real directory layout.
    const layout = join(realpathSync(dir), 'layout');
    mkdirSync(join(layout, 'tools'), { recursive: true });
    mkdirSync(join(layout, 'src-tauri'), { recursive: true });
    mkdirSync(join(layout, 'engine'), { recursive: true });
    writeFileSync(join(layout, 'tools', 'set-release-version.mjs'), toolSrc);
    writeFileSync(
      join(layout, 'src-tauri', 'tauri.conf.json'),
      JSON.stringify({ version: '0.1.0', bundle: { resources: { '../engine/server.py': 'engine/server.py' } } }, null, 2),
    );
    const out = execFileSync(process.execPath, [join(layout, 'tools', 'set-release-version.mjs'), 'v4.9.9'], {
      encoding: 'utf8',
    });
    assert.match(out, /4\.9\.9/);
    const updatedCfg = JSON.parse(readFileSync(join(layout, 'src-tauri', 'tauri.conf.json'), 'utf8'));
    assert.equal(updatedCfg.version, '4.9.9');
    assert.equal(
      updatedCfg.bundle.resources['../engine/desktop_version.txt'],
      'engine/desktop_version.txt',
      'set-release-version.mjs must register ../engine/desktop_version.txt in explicit bundle.resources',
    );
    assert.equal(readFileSync(join(layout, 'engine', 'desktop_version.txt'), 'utf8').trim(), '4.9.9');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

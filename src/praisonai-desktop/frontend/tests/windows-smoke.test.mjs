/**
 * The Windows install check is meant for a Windows CI runner. These tests read
 * it as text and hold the parts that make it safe to run and that make a pass
 * mean something. They cannot show that it works: only a run on Windows does.
 */
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import test from 'node:test';

const script = readFileSync(
  new URL('../../tools/windows-install-smoke.ps1', import.meta.url), 'utf8')
  .replace(/\r\n/g, '\n');
// Rules apply to what runs, not to what a comment says about it.
const code = script
  .replace(/<#[\s\S]*?#>/g, '')
  .split('\n')
  .filter((line) => !/^\s*#/.test(line))
  .join('\n');
const body = code.slice(code.indexOf('$ErrorActionPreference'));
const cleanup = code.slice(code.lastIndexOf('finally {'));

test('it takes the installer, the version, the interpreter and a time limit', () => {
  const params = code.slice(code.indexOf('param('), code.indexOf('$ErrorActionPreference'));
  for (const name of ['Setup', 'Version', 'Python']) {
    assert.match(params, new RegExp(`Mandatory = \\$true\\)\\]\\[string\\]\\$${name}\\b`),
                 `-${name} is not a required parameter`);
  }
  assert.match(params, /\[int\]\$TimeoutSeconds\s*=\s*180\b/, '-TimeoutSeconds does not default to 180');
  assert.match(body, /^\$ErrorActionPreference\s*=\s*'Stop'/, 'an error would not stop the script');
});

test('it refuses to run outside CI before it does anything', () => {
  const guard = body.search(/if \(\$env:CI -ne 'true'\) \{\s*throw /);
  assert.notEqual(guard, -1, 'the CI guard is gone');
  for (const action of ['Resolve-Path', 'New-Item', 'Start-Process', 'Stop-Process', 'Remove-Item']) {
    const at = body.indexOf(action);
    assert.notEqual(at, -1, `${action} is gone`);
    assert.ok(guard < at, `${action} comes before the CI guard`);
  }
});

test('it stops before the clean-up block if the app is already there', () => {
  const start = body.indexOf('\ntry {');
  assert.notEqual(start, -1, 'the main try block is gone');
  for (const message of ['already installed', 'already running']) {
    const at = body.indexOf(`{ throw 'PraisonAI is ${message}.' }`);
    assert.notEqual(at, -1, `nothing stops the script when the app is ${message}`);
    assert.ok(at < start, `the clean-up would remove an app that was ${message}`);
  }
});

test('the app gets its own data folder and the given interpreter before it starts', () => {
  const launch = body.indexOf('Start-Process $exe');
  assert.notEqual(launch, -1, 'the installed app is never started');
  for (const setting of [
    '$env:PRAISONAI_DESKTOP_HOME = $dataDir',
    '$env:PRAISONAI_PYTHON = $Python',
    "'engine\\server.py'",
  ]) {
    const at = body.indexOf(setting);
    assert.notEqual(at, -1, `${setting} is gone`);
    assert.ok(at < launch, `${setting} comes after the app has started`);
  }
  assert.match(body, /Start-Process \$Setup -ArgumentList '\/S' -Wait -PassThru/,
               'the installer does not run silently to its end');
  assert.match(body, /\$installer\.ExitCode -ne 0\) \{ throw /, 'the exit code of the installer is ignored');
});

test('it passes only when the engine reports ok and the expected version', () => {
  assert.match(body, /Join-Path \$dataDir 'engine\.lock'/, 'the lockfile is not read from the new folder');
  assert.match(body, /http:\/\/127\.0\.0\.1:[^"\s]+\/health"/, 'the engine is never asked for its health');
  assert.match(body, /\$health\.ok -eq \$true -and \$health\.shell_version -eq \$Version\) \{ \$exitCode = 0 \}/,
               'a pass does not depend on both ok and shell_version');
  assert.equal(body.match(/\$exitCode = 0\b/g)?.length, 1, 'there is a second way to pass');
  assert.match(body, /\$exitCode = 1\b/, 'the script does not start from failure');
  assert.match(body, /\$app\.HasExited\) \{ throw /, 'an app that exits does not fail the check at once');
  assert.match(body, /AddSeconds\(\$TimeoutSeconds\)/, '-TimeoutSeconds is ignored');
  assert.match(body, /-ge \$deadline\) \{ throw /, 'the wait has no end');
  assert.match(body, /\nexit \$exitCode\s*$/, 'the result is not the exit code');
  assert.doesNotMatch(body, /\bexit 0\b/, 'the script can leave with success early');
});

test('it always cleans up, and stops processes only by id', () => {
  assert.notEqual(code.lastIndexOf('finally {'), -1, 'there is no finally block');
  assert.match(cleanup, /Start-Process \$uninstaller -ArgumentList '\/S' -Wait/, 'the app stays installed');
  assert.match(cleanup, /Remove-Item -LiteralPath \$dataDir -Recurse/, 'the temporary folder stays');

  const app = cleanup.indexOf('Stop-Process -Id $app.Id');
  const engine = cleanup.indexOf('Stop-Process -Id $enginePid');
  assert.ok(app !== -1 && engine !== -1, 'a process is left running');
  assert.ok(app < engine, 'the app restarts an engine that is stopped before it');
  assert.doesNotMatch(code, /Stop-Process\b(?! -Id \$)/i, 'it stops processes by something else, such as -Name');
  assert.doesNotMatch(code, /taskkill/i, 'it stops processes with taskkill');
});

test('it never prints a secret', () => {
  assert.doesNotMatch(code, /engine\.token/i, 'it touches the token of the engine');
  assert.doesNotMatch(code, /\bEnv:(?!\w)|GetEnvironmentVariables/i, 'it lists the environment variables');
});

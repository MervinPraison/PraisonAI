/**
 * Compute providers: where an agent's tools run.
 *
 * praisonai-ts had none at all, so `toolsRunOn` had nothing to select and was
 * reported as unhonoured. Python has six in a separate package; these are the
 * contract plus the two providers that need no SDK.
 */
import { ChildProcess } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {
  ComputeError,
  DockerCompute,
  LocalCompute,
  listComputeProviders,
  registerComputeProvider,
  resolveComputeProvider,
} from '../../../src/compute';
import { toolPlaceNames } from '../../../src/agent/features/placement';

/** A command that the shell of every system starts: this Node with a script. */
const node = (script: string) => `"${process.execPath}" -e "${script}"`;

describe('LocalCompute', () => {
  it('runs a command and returns its output', async () => {
    const local = new LocalCompute();
    const instance = await local.provision();
    const result = await local.execute(instance.id, 'echo hello-from-compute');
    expect(result.stdout.trim()).toBe('hello-from-compute');
    expect(result.exitCode).toBe(0);
    expect(result.timedOut).toBe(false);
  });

  it('reports a timeout as its own outcome, not as a failing exit code', async () => {
    // "We do not know the answer" and "the answer is no" are different;
    // collapsing them makes a slow command look like a failing one.
    const local = new LocalCompute();
    const instance = await local.provision();
    const result = await local.execute(instance.id, node('setTimeout(() => {}, 5000)'), { timeoutSeconds: 0.2 });
    expect(result.timedOut).toBe(true);
    expect(result.exitCode).toBeNull();
  });

  it('passes the quotes of a command on as they are', async () => {
    const local = new LocalCompute();
    const instance = await local.provision();
    const result = await local.execute(instance.id, node("console.log('two  words')"));
    expect(result).toMatchObject({ stdout: 'two  words\n', stderr: '', exitCode: 0 });
  });

  it('a timeout terminates descendant processes, not just the shell', async () => {
    // exec's own `timeout` kills only the shell; a child it spawned keeps
    // running. Verify with a descendant that writes a marker once it sees `go`,
    // which is written only AFTER the timeout: if the descendant was ended too,
    // the marker never appears.
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-timeout-'));
    const file = (name: string) => path.join(dir, name);
    // It ends by itself, so a survivor does not outlive the test run.
    fs.writeFileSync(file('descendant.js'), `
      const fs = require('fs');
      fs.writeFileSync('started', '');
      setInterval(() => { if (fs.existsSync('go')) { fs.writeFileSync('marker', ''); process.exit(); } }, 20);
      setTimeout(() => process.exit(), 10000);`);
    // Its output is detached so that a survivor cannot hold execute() open.
    fs.writeFileSync(file('program.js'), `
      require('child_process').spawn(process.execPath, ['descendant.js'], { stdio: 'ignore' });
      setTimeout(() => {}, 10000);`);
    try {
      const local = new LocalCompute();
      const instance = await local.provision({ workdir: dir });
      const result = await local.execute(instance.id, `"${process.execPath}" program.js`, { timeoutSeconds: 3 });
      expect(result.timedOut).toBe(true);
      expect(fs.existsSync(file('started'))).toBe(true);
      fs.writeFileSync(file('go'), '');
      await new Promise((r) => setTimeout(r, 500)); // many looks of a survivor
      expect(fs.existsSync(file('marker'))).toBe(false);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true, maxRetries: 10 });
    }
  });

  it('control: a failing command reports a non-zero exit, not a timeout', async () => {
    const local = new LocalCompute();
    const instance = await local.provision();
    const result = await local.execute(instance.id, 'exit 3');
    expect(result.timedOut).toBe(false);
    expect(result.exitCode).toBe(3);
  });

  it('an unknown instance raises rather than silently doing nothing', async () => {
    const local = new LocalCompute();
    await expect(local.execute('nope', 'echo hi')).rejects.toThrow(ComputeError);
  });

  it('a stopped instance will not run commands', async () => {
    const local = new LocalCompute();
    const instance = await local.provision();
    await local.shutdown(instance.id);
    expect((await local.getStatus(instance.id))?.status).toBe('stopped');
    await expect(local.execute(instance.id, 'echo hi')).rejects.toThrow(/not running/);
  });

  it('lists what it provisioned', async () => {
    const local = new LocalCompute();
    await local.provision();
    await local.provision();
    expect((await local.listInstances()).length).toBe(2);
  });
});

describe('the registry', () => {
  it('ships local, docker and the cloud providers', () => {
    expect(listComputeProviders()).toEqual(['daytona', 'docker', 'e2b', 'local', 'modal']);
  });

  it('resolves a name to a provider', () => {
    expect(resolveComputeProvider('local')).toBeInstanceOf(LocalCompute);
    expect(resolveComputeProvider('docker')).toBeInstanceOf(DockerCompute);
  });

  it('an unknown provider raises and lists what exists', () => {
    // Falling back to local would run on the HOST something the caller asked to
    // sandbox -- a security property, not an inconvenience.
    expect(() => resolveComputeProvider('elsewhere')).toThrow(/Unknown compute provider/);
    expect(() => resolveComputeProvider('elsewhere')).toThrow(/docker, e2b, local/);
  });

  it('control: an empty target means "no provider", not an error', () => {
    expect(resolveComputeProvider(undefined)).toBeNull();
    expect(resolveComputeProvider('')).toBeNull();
  });

  it('a custom provider can be registered without touching the registry file', () => {
    const custom: any = { name: 'fake', execute: async () => ({}) };
    registerComputeProvider('fake', () => custom);
    expect(resolveComputeProvider('fake')).toBe(custom);
    expect(listComputeProviders()).toContain('fake');
  });

  it('a registered custom provider is also selectable through toolsRunOn', () => {
    const custom: any = { name: 'mine', execute: async () => ({}) };
    registerComputeProvider('mine', () => custom);
    expect(toolPlaceNames()).toContain('mine');
  });

  it('an object implementing execute() is accepted directly', () => {
    const provider: any = { name: 'inline', execute: async () => ({}) };
    expect(resolveComputeProvider(provider)).toBe(provider);
  });

  it('an object that cannot execute is refused', () => {
    expect(() => resolveComputeProvider({} as any)).toThrow(ComputeError);
  });
});

describe('DockerCompute', () => {
  it('reports availability honestly rather than assuming', async () => {
    // `docker info`, not `docker --version`: the CLI can exist while the daemon
    // is down, and a provider that says available then fails on provision is
    // worse than one that says no.
    const available = await new DockerCompute().isAvailable();
    expect(typeof available).toBe('boolean');
  });

  it('refuses to exec against a container it never started', async () => {
    await expect(new DockerCompute().execute('nope', 'echo hi')).rejects.toThrow(/No such container/);
  });

  // The next cases exercise the host-side `docker` calls without a real daemon
  // by stubbing the one seam every docker command flows through: `runOnHost`.
  function fakeDocker(hostResponses: (cmd: string) => any): DockerCompute {
    const docker = new DockerCompute();
    (docker as any).runOnHost = async (args: string[]) => hostResponses(['docker', ...args].join(' '));
    return docker;
  }
  const ok = (stdout = '') => ({ stdout, stderr: '', exitCode: 0, timedOut: false, durationMs: 1 });

  it('a failed `docker rm -f` raises instead of reporting success', async () => {
    // A container reported stopped while still running is exactly the silent
    // wrongness this package guards against.
    const docker = fakeDocker((cmd) =>
      cmd.startsWith('docker run')
        ? ok('container123')
        : cmd.startsWith('docker rm')
          ? { stdout: '', stderr: 'daemon error', exitCode: 1, timedOut: false, durationMs: 1 }
          : ok()
    );
    const instance = await docker.provision();
    await expect(docker.shutdown(instance.id)).rejects.toThrow(/Could not remove container/);
    expect((await docker.getStatus(instance.id))?.status).toBe('error');
  });

  it('control: a clean removal resolves and forgets the container', async () => {
    const docker = fakeDocker(() => ok('ok1'));
    const instance = await docker.provision();
    await expect(docker.shutdown(instance.id)).resolves.toBeUndefined();
    // A clean removal drops the container from tracking entirely.
    expect(await docker.getStatus(instance.id)).toBeNull();
  });

  it.each([[124, 'most images'], [143, 'busybox, as in alpine']])('a container-side timeout (exit %i, %s) is surfaced as timedOut, not a plain non-zero exit', async (exitCode) => {
    // The timeout is enforced INSIDE the container via `timeout`; its exit code
    // must map back to the provider's timeout outcome.
    const docker = fakeDocker((cmd) =>
      cmd.startsWith('docker run')
        ? ok('container123')
        : { stdout: '', stderr: '', exitCode, timedOut: false, durationMs: 1005 }
    );
    const instance = await docker.provision();
    const result = await docker.execute(instance.id, 'sleep 100', { timeoutSeconds: 1 });
    expect(result.timedOut).toBe(true);
    expect(result.exitCode).toBeNull();
    // A command that exits with this code by itself, well within its time, did not time out.
    expect(await docker.execute(instance.id, `exit ${exitCode}`, { timeoutSeconds: 60 })).toMatchObject({ timedOut: false, exitCode });
  });

  it('wraps the in-container command in `timeout` so the process is killed, not just the host client', async () => {
    let seen = '';
    const docker = fakeDocker((cmd) => {
      if (cmd.startsWith('docker run')) return ok('container123');
      seen = cmd;
      return ok('done');
    });
    const instance = await docker.provision();
    await docker.execute(instance.id, 'echo hi', { timeoutSeconds: 7 });
    expect(seen).toContain('timeout -k 5 7');
  });

  it('starts docker without a shell, as the one of Windows knows no single quotes', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'docker args-'));
    const log = path.join(dir, 'log');
    // Node under the name of docker, with a script that writes down the arguments and ends it.
    if (process.platform === 'win32') fs.copyFileSync(process.execPath, path.join(dir, 'docker.exe'));
    else fs.symlinkSync(process.execPath, path.join(dir, 'docker'));
    const script = path.join(dir, 'docker.cjs').replace(/\\/g, '/');
    fs.writeFileSync(script, `require('fs').appendFileSync(${JSON.stringify(log)}, JSON.stringify([require('path').basename(process.argv[1]), ...process.argv.slice(2)]) + '\\n');
      console.log('box1');
      process.exit(0);`);
    const env = { ...process.env };
    const started = jest.spyOn(ChildProcess.prototype as any, 'spawn');
    try {
      Object.assign(process.env, { PATH: `${dir}${path.delimiter}${env.PATH}`, NODE_OPTIONS: `--require "${script}"` });
      const docker = new DockerCompute();
      expect(await docker.isAvailable()).toBe(true);
      const { id } = await docker.provision({ image: 'my/image:1', env: { WHO: 'you & me' } });
      await docker.execute(id, `echo "it's" & echo two`, { timeoutSeconds: 7 });
      await docker.shutdown(id);
      expect(started.mock.calls.map(([options]: any) => options.file)).toEqual(['docker', 'docker', 'docker', 'docker']);
    } finally {
      started.mockRestore();
      for (const name of ['PATH', 'NODE_OPTIONS']) {
        if (env[name] === undefined) delete process.env[name];
        else process.env[name] = env[name];
      }
    }
    const calls = fs.readFileSync(log, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5 });
    expect(calls).toEqual([
      ['info', '--format', '{{.ServerVersion}}'],
      ['run', '-d', '--rm', '-w', '/workspace', '-e', 'WHO=you & me', 'my/image:1', 'sh', '-c', 'sleep infinity'],
      ['exec', '-w', '/workspace', 'box1', 'sh', '-c', `timeout -k 5 7 sh -c 'echo "it'\\''s" & echo two'`],
      ['rm', '-f', 'box1'],
    ]);
  });
});

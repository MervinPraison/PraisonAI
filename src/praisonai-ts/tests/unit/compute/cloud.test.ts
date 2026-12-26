/**
 * Cloud sandboxes. Daytona is a local server that speaks its REST API and runs
 * the commands for real; E2B and Modal stand in for the vendors' packages.
 */
import { spawnSync } from 'child_process';
import { mkdtempSync, realpathSync } from 'fs';
import { createServer, type Server } from 'http';
import type { AddressInfo } from 'net';
import { tmpdir } from 'os';
import { join } from 'path';
import { Agent } from '../../../src';
import { ComputeToolPlace, DockerCompute, LocalCompute, registerComputeProvider } from '../../../src/compute';
import { DaytonaCompute } from '../../../src/compute/daytona';
import { E2BCompute } from '../../../src/compute/e2b';
import { ModalCompute } from '../../../src/compute/modal';
import { writeTimeoutCommand } from '../../helpers/linux-timeout';
import { removeFolder } from '../../helpers/remove-folder';

/**
 * A cloud sandbox is a Linux computer. Its commands run here, on the computer of
 * the test: not on Windows, which has neither /bin/sh nor /tmp.
 */
const itOnUnix = process.platform === 'win32' ? it.skip : it;

const path = process.env.PATH;
let programs: string;
beforeAll(() => {
  programs = mkdtempSync(join(tmpdir(), 'sandbox-programs-'));
  if (process.platform !== 'darwin') return;
  writeTimeoutCommand(programs);
  process.env.PATH = `${programs}:${path}`;
});
afterAll(() => {
  process.env.PATH = path;
  removeFolder(programs);
});

const shell = (command: string, o: { cwd?: string; env?: Record<string, string>; timeoutMs?: number } = {}) => {
  const r = spawnSync('/bin/sh', ['-c', command], { encoding: 'utf8', cwd: o.cwd, env: { PATH: process.env.PATH, ...o.env } as any, timeout: o.timeoutMs });
  return { stdout: r.stdout, stderr: r.stderr, exitCode: r.status, late: (r.error as any)?.code === 'ETIMEDOUT' };
};

const e2bCalls: any[] = [];
jest.mock('e2b', () => ({
  Sandbox: {
    async create(...args: any[]) {
      e2bCalls.push(['create', ...args]);
      return {
        sandboxId: 'e2b-1',
        kill: async () => { e2bCalls.push(['kill']); return true; },
        commands: {
          async run(command: string, o: any) {
            const r = shell(command, { cwd: o.cwd, env: o.envs, timeoutMs: o.timeoutMs });
            if (r.late) throw Object.assign(new Error('deadline'), { name: 'TimeoutError' });
            if (r.exitCode !== 0) throw Object.assign(new Error(`exit status ${r.exitCode}`), { name: 'CommandExitError', ...r });
            return r;
          },
        },
      };
    },
  },
}), { virtual: true });

const modalCalls: any[] = [];
jest.mock('modal', () => ({
  ModalClient: class {
    profile: any;
    constructor(params: any) { modalCalls.push(['client', params]); this.profile = params; }
    apps = { fromName: async (name: string, o: any) => { modalCalls.push(['app', name, o]); return { name }; } };
    images = { fromRegistry: (tag: string) => ({ tag }) };
    sandboxes = {
      create: async (app: any, image: any, o: any) => {
        modalCalls.push(['create', image.tag, o]);
        return {
          sandboxId: 'sb-1',
          terminate: async () => { modalCalls.push(['terminate']); },
          exec: async (command: string[], opts: any) => {
            const r = spawnSync(command[0], command.slice(1), { encoding: 'utf8', cwd: opts.workdir, env: { PATH: process.env.PATH, ...opts.env } as any });
            return { stdout: { readText: async () => r.stdout }, stderr: { readText: async () => r.stderr }, wait: async () => r.status! };
          },
        };
      },
    };
  },
}), { virtual: true });

describe('Daytona', () => {
  let server: Server;
  let base: string;
  let requests: Array<{ line: string; key?: string; body: any }>;
  let states: string[];
  let proxy: string | undefined;

  beforeEach(async () => {
    requests = [];
    states = ['pulling_snapshot', 'started'];
    server = createServer(async (req, res) => {
      let text = '';
      for await (const part of req) text += part;
      const body = text ? JSON.parse(text) : undefined;
      requests.push({ line: `${req.method} ${req.url}`, key: req.headers.authorization, body });
      const reply = (status: number, json: unknown) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(json)); };
      const sandbox = () => ({ id: 'box 1', state: states.length > 1 ? states.shift() : states[0], errorReason: 'no such image', toolboxProxyUrl: proxy });
      if (req.headers.authorization !== 'Bearer dt-key') return reply(401, { message: 'Invalid credentials' });
      if (req.url === '/api/sandbox/box%201/toolbox-proxy-url') return reply(200, { url: `${base}/toolbox` });
      if (req.url === '/toolbox/box%201/process/execute') {
        const r = shell(`{ ${body.command}\n} 2>&1`, { cwd: body.cwd, env: body.envs, timeoutMs: body.timeout * 1000 });
        return r.late ? reply(408, { message: 'command execution timeout' }) : reply(200, { exitCode: r.exitCode, result: r.stdout });
      }
      if (req.url!.startsWith('/api/sandbox')) return reply(200, sandbox());
      return reply(404, {});
    });
    await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    proxy = `${base}/toolbox`;
  });
  afterEach(() => new Promise<void>((done) => { server.closeAllConnections(); server.close(() => done()); }));

  const make = () => new DaytonaCompute({ apiKey: 'dt-key', apiUrl: `${base}/api` });

  itOnUnix('starts a sandbox, runs commands in it and deletes it', async () => {
    const daytona = make();
    const { id } = await daytona.provision({ image: 'python:3.12-slim', memoryMb: 2048, cpu: 2, env: { WHO: 'you there' }, idleTimeoutS: 600 });
    expect(requests[0]).toMatchObject({
      line: 'POST /api/sandbox',
      body: { buildInfo: { dockerfileContent: 'FROM python:3.12-slim\n' }, memory: 2, cpu: 2, env: { WHO: 'you there' }, autoStopInterval: 10, autoDeleteInterval: 0 },
    });
    expect(await daytona.execute(id, 'echo "hi $WHO"')).toMatchObject({ stdout: 'hi you there\n', exitCode: 0, timedOut: false });
    expect(await daytona.execute(id, 'echo bad >&2; exit 3')).toMatchObject({ stdout: 'bad\n', exitCode: 3 });
    expect(await daytona.execute(id, 'sleep 5', { timeoutSeconds: 0.2 })).toMatchObject({ exitCode: null, timedOut: true });
    await daytona.shutdown(id);
    expect(requests.at(-1)!.line).toBe('DELETE /api/sandbox/box%201');
    await expect(daytona.execute(id, 'true')).rejects.toThrow(/No such daytona sandbox/);
  });

  itOnUnix('asks for the command address when the sandbox does not carry it', async () => {
    proxy = undefined;
    const daytona = make();
    const { id } = await daytona.provision();
    expect(requests[0].body.buildInfo).toBeUndefined();
    expect((await daytona.execute(id, 'echo ok')).stdout).toBe('ok\n');
  });

  it('says why a sandbox did not start, and removes it', async () => {
    states = ['build_failed'];
    await expect(make().provision({ image: 'nope' })).rejects.toThrow(/did not start \(build_failed\): no such image/);
    expect(requests.at(-1)!.line).toBe('DELETE /api/sandbox/box%201');
  });

  it('passes on what the service says about a wrong key, and never sends the key to a plain http address of an https API', async () => {
    await expect(new DaytonaCompute({ apiKey: 'wrong', apiUrl: `${base}/api` }).provision()).rejects.toThrow('Daytona answered 401: Invalid credentials');
    const strict: any = new DaytonaCompute({ apiKey: 'dt-key' });
    expect(() => strict.checkedProxy('http://elsewhere.example/toolbox')).toThrow(/not https/);
    expect(JSON.stringify(strict)).not.toContain('dt-key');
  });

  itOnUnix('runs an agent\'s code and tools there', async () => {
    registerComputeProvider('daytona-test', make);
    const agent = new Agent({ instructions: 'x', verbose: false, sandbox: 'daytona-test' });
    expect(await agent.executeCode('print(6 * 7)')).toMatchObject({ success: true, stdout: '42\n' });
    expect(requests.at(-1)!.line).toBe('DELETE /api/sandbox/box%201');
    const place = new ComputeToolPlace(make(), { greet: 'echo "$GREETING" {{who}}' }, { env: { GREETING: 'hello' } });
    expect(await place.runTool('greet', { who: 'a; b' }, async () => 'on the host')).toBe('hello a; b\n');
    await place.shutdown();
  });
});

describe('E2B', () => {
  itOnUnix('uses the image as a template name and treats a failed command as an answer', async () => {
    const e2b = new E2BCompute({ apiKey: 'e2b-key' });
    const { id } = await e2b.provision({ image: 'my-template', env: { A: '1' }, networking: { type: 'none' } });
    expect(e2bCalls[0]).toEqual(['create', 'my-template', { apiKey: 'e2b-key', timeoutMs: 300_000, envs: { A: '1' }, allowInternetAccess: false }]);
    expect(await e2b.execute(id, 'echo $A')).toMatchObject({ stdout: '1\n', exitCode: 0 });
    expect(await e2b.execute(id, 'echo out; echo err >&2; exit 4')).toMatchObject({ stdout: 'out\n', stderr: 'err\n', exitCode: 4, timedOut: false });
    expect(await e2b.execute(id, 'sleep 5', { timeoutSeconds: 0.2 })).toMatchObject({ exitCode: null, timedOut: true });
    await e2b.shutdown(id);
    expect(e2bCalls.at(-1)).toEqual(['kill']);
    await expect(e2b.provision({ cpu: 4 })).rejects.toThrow(/in the template/);
    expect(JSON.stringify(e2b)).not.toContain('e2b-key');
  });

  it('says what is missing without a key', async () => {
    const agent = new Agent({ instructions: 'x', verbose: false, sandbox: 'e2b' });
    const saved = process.env.E2B_API_KEY;
    delete process.env.E2B_API_KEY;
    try {
      await expect(agent.executeCode('print(1)')).rejects.toThrow(/needs E2B_API_KEY/);
    } finally {
      if (saved !== undefined) process.env.E2B_API_KEY = saved;
    }
  });
});

itOnUnix('Modal: runs commands with the time limit inside the sandbox', async () => {
  const modal = new ModalCompute({ tokenId: 'ak-1', tokenSecret: 'as-1' });
  const { id } = await modal.provision({ memoryMb: 256, workdir: '/tmp' });
  expect(modalCalls).toEqual([
    ['client', { tokenId: 'ak-1', tokenSecret: 'as-1' }],
    ['app', 'praisonai-compute', { createIfMissing: true }],
    ['create', 'python:3.12-slim', { timeoutMs: 300_000, memoryMiB: 256 }],
  ]);
  expect(await modal.execute(id, 'pwd; echo e >&2; exit 2')).toMatchObject({ stdout: `${realpathSync('/tmp')}\n`, stderr: 'e\n', exitCode: 2 });
  expect(await modal.execute(id, 'sleep 5', { timeoutSeconds: 0.2 })).toMatchObject({ exitCode: null, timedOut: true });
  await modal.shutdown(id);
  expect(modalCalls.at(-1)).toEqual(['terminate']);
  expect(JSON.stringify(modal)).not.toContain('as-1');
});

it('Modal without credentials says so, and does not wait for an answer', async () => {
  const modal = new ModalCompute();
  expect(await modal.isAvailable()).toBe(false);
  await expect(modal.provision()).rejects.toThrow(/MODAL_TOKEN_ID and MODAL_TOKEN_SECRET/);
});

it('a limit that cannot be enforced is refused, not ignored', async () => {
  await expect(new LocalCompute().provision({ networking: { type: 'none' } })).rejects.toThrow(/cannot limit/);
  expect(() => new Agent({ instructions: 'x', sandbox: { resourceLimits: { memoryMb: 64 } } })).toThrow(/subprocess sandbox cannot enforce/);
});

it('a failed setup command ends the instance', async () => {
  const local = new LocalCompute();
  await expect(local.provision({ setup: [`node -e "console.error('missing tool'); process.exit(9)"`] })).rejects.toThrow(/missing tool/);
  expect((await local.listInstances())[0].status).toBe('stopped');
});

it('Docker: limits reach `docker run`', async () => {
  const docker: any = new DockerCompute();
  const commands: string[] = [];
  docker.runOnHost = async (args: string[]) => { commands.push(args.join(' ')); return { stdout: 'c1\n', stderr: '', exitCode: 0, timedOut: false, durationMs: 1 }; };
  await docker.provision({ cpu: 1, memoryMb: 512, networking: { type: 'none' }, options: { pidsLimit: 128 } });
  expect(commands[0]).toContain('--cpus 1 --memory 512m --network none --pids-limit 128');
  await docker.shutdown('c1');
});

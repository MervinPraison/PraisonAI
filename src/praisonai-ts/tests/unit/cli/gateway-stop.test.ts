/** `gateway stop`, and the lock of `gateway start`, each command in a process of its own. */
import { lookup } from 'dns/promises';
import * as fs from 'fs';
import * as net from 'net';
import * as os from 'os';
import * as path from 'path';
import { bundle, startScript, type Child } from '../../helpers/bundle';

let folder: string;
let cli: string;
let home: string;
let port: number;
let lockFile: string;
const children: Child[] = [];

const start = (script: string, args: string[], env: Record<string, string> = {}): Child => {
  const child = startScript(script, args, { HOME: home, USERPROFILE: home, OPENAI_API_KEY: 'sk-dummy', NODE_DISABLE_COMPILE_CACHE: '1', ...env });
  children.push(child);
  return child;
};
const gateway = (...args: string[]) => start(cli, ['gateway', ...args]);
const startGateway = (...args: string[]) => gateway('start', '--config', path.join(home, 'gateway.yaml'), ...args);
const freePort = () => new Promise<number>((done, fail) => {
  const server = net.createServer().on('error', fail).listen(0, '127.0.0.1', () => {
    const { port: free } = server.address() as net.AddressInfo;
    server.close(() => done(free));
  });
});

beforeAll(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-stop-'));
  cli = bundle("require('./src/cli')", path.join(folder, 'cli.js'));
});
afterAll(() => fs.rmSync(folder, { recursive: true, force: true }));
beforeEach(async () => {
  home = fs.mkdtempSync(path.join(folder, 'home-'));
  fs.writeFileSync(path.join(home, 'gateway.yaml'), 'agents: { helper: { instructions: You help. } }\nchannels: {}\n');
  port = await freePort();
  lockFile = path.join(home, '.praisonai', `gateway-127_0_0_1-${port}.pid`);
});
afterEach(async () => {
  for (const { process } of children) if (process.exitCode === null && process.signalCode === null) process.kill('SIGKILL');
  await Promise.all(children.splice(0).map((one) => one.ended));
});

describe('praisonai-ts gateway stop', () => {
  it('ends the gateway that runs, which nobody can start twice', async () => {
    const first = startGateway('--port', String(port));
    await first.printed('Press Ctrl+C');
    const pid = first.process.pid!;
    const at = `127.0.0.1:${port}`;

    const second = await startGateway('--port', String(port)).ended;
    expect(second).toMatchObject({ code: 1, out: '', err: `Error: A gateway is already running on ${at} (PID ${pid}). Stop it with: praisonai-ts gateway stop --port ${port}\n` });

    expect(await gateway('stop', '--port', String(port)).ended).toMatchObject({ code: 0, out: `Gateway stopped (PID ${pid})\n`, err: '' });
    expect(await first.ended).toMatchObject({ code: 0, signal: null });
    expect(fs.existsSync(lockFile)).toBe(false);

    expect(await gateway('stop', '--port', String(port)).ended).toMatchObject({ code: 1, out: '', err: `Error: No gateway PID lock found. Gateway may not be running on ${at}\n` });
  }, 30_000);

  it('lets one of two gateways run that start at the same moment', async () => {
    const both = [startGateway('--port', String(port)), startGateway('--port', String(port))];
    const [winner, loser] = await Promise.race(both.map((one, i) => one.ended.then((end) => [both[1 - i], end] as const)));
    expect(loser).toMatchObject({ code: 1, err: expect.stringContaining(`already running on 127.0.0.1:${port} (PID ${winner.process.pid})`) });
    await winner.printed('Press Ctrl+C');
    winner.process.kill('SIGTERM');
    expect((await winner.ended).code).toBe(0);
    expect(fs.readdirSync(path.dirname(lockFile))).toEqual([]);
  }, 30_000);

  it('removes the file of a gateway that crashed, and leaves the program alone that got its number', async () => {
    const crashed = startGateway('--port', String(port));
    await crashed.printed('Press Ctrl+C');
    crashed.process.kill('SIGKILL');
    await crashed.ended;
    const lines = fs.readFileSync(lockFile, 'utf8').split('\n');
    expect(lines[0]).toBe(String(crashed.process.pid));
    // It ran a minute ago: no system gives its number to another program within two seconds, which is as exactly as macOS tells.
    lines[3] = String(Number(lines[3]) - 60);

    const other = start(bundle("console.log('up'); setInterval(() => {}, 1000)", path.join(home, 'other.js')), []);
    await other.printed('up');
    for (const force of [[], ['--force']]) {
      fs.writeFileSync(lockFile, [other.process.pid, ...lines.slice(1)].join('\n'));
      expect(await gateway('stop', '--port', String(port), ...force).ended).toMatchObject({ code: 0, out: `The gateway on 127.0.0.1:${port} is not running any more (stale lock removed).\n` });
      expect(fs.existsSync(lockFile)).toBe(false);
    }
    expect(other.process.signalCode).toBeNull();

    fs.writeFileSync(lockFile, [other.process.pid, ...lines.slice(1)].join('\n'));
    const next = startGateway('--port', String(port));
    await next.printed('Press Ctrl+C');
    expect(fs.readFileSync(lockFile, 'utf8')).toMatch(new RegExp(`^${next.process.pid}\n`));
    expect(await gateway('stop', '--json', '--port', String(port)).ended).toMatchObject({ code: 0, out: `${JSON.stringify({ success: true, stopped: true, pid: next.process.pid, host: '127.0.0.1', port })}\n` });
  }, 30_000);

  it('ends a gateway that hangs only with --force, here one at an IPv6 address', async () => {
    const script = bundle(`
      const { GatewayPIDLock } = require('./src/gateway/pid-lock');
      process.on('SIGTERM', () => {});
      new GatewayPIDLock({ host: '::1', port: ${port} }).acquireLock().then(() => console.log('up'));
      setInterval(() => {}, 1000);`, path.join(home, 'hangs.js'));
    const hangs = start(script, []);
    await hangs.printed('up');
    lockFile = path.join(home, '.praisonai', `gateway-__1-${port}.pid`);
    expect((await startGateway('--port', String(port), '--host', '::1').ended).err).toContain(`already running on [::1]:${port} (PID ${hangs.process.pid}). Stop it with: praisonai-ts gateway stop --host ::1 --port ${port}\n`);
    const stop = (options: string) => start(bundle(`
      require('./src/cli/features/gateway-process').stopGateway(${options}, false, 200).catch((error) => { console.log(error.message); process.exitCode = 1; });`, path.join(home, 'stop.js')), []).ended;
    expect(await stop(`{ host: '::1', port: ${port} }`)).toMatchObject({ code: 1, out: `The gateway (PID ${hangs.process.pid}) did not end within 0.2 seconds. End it at once with: praisonai-ts gateway stop --host ::1 --port ${port} --force\n` });
    expect(fs.existsSync(lockFile)).toBe(true);
    expect(await stop(`{ host: '[::1]', port: ${port}, force: true }`)).toMatchObject({ code: 0, out: `Gateway stopped (PID ${hangs.process.pid})\n` });
    expect(await hangs.ended).toMatchObject({ signal: 'SIGKILL' });
    expect(fs.existsSync(lockFile)).toBe(false);
  }, 30_000);

  it.each(['0.0.0.0', 'localhost'])('finds the gateway that listens on %s and answers at 127.0.0.1', async (host) => {
    fs.appendFileSync(path.join(home, 'gateway.yaml'), 'gateway: { auth_token: a-token-of-the-test }\n');
    const running = startGateway('--port', String(port), '--host', host);
    await running.printed('Press Ctrl+C');
    const { pid } = running.process;
    // Where `localhost` is ::1 first, such a gateway does not have 127.0.0.1: it is named as it was started.
    const elsewhere = host === 'localhost' && (await lookup('localhost')).address !== '127.0.0.1';
    const at = elsewhere ? ['--host', host] : [];
    const named = `${elsewhere ? host : '127.0.0.1'}:${port}`;
    const option = elsewhere ? ` --host ${host}` : '';
    expect(await startGateway('--port', String(port), ...at).ended).toMatchObject({ code: 1, err: `Error: A gateway is already running on ${named} (PID ${pid}). Stop it with: praisonai-ts gateway stop${option} --port ${port}\n` });
    expect((await gateway('status', '--port', String(port), ...at).ended).out).toContain(`PID ${pid}`);
    // The file of one that ended is not in the way.
    fs.writeFileSync(lockFile, `${2 ** 31 - 1}\n127.0.0.1\n${port}\n1\n\n`);
    expect(await gateway('stop', '--port', String(port), ...at).ended).toMatchObject({ code: 0, out: `Gateway stopped (PID ${pid})\n` });
    expect((await running.ended).code).toBe(0);
    expect(fs.readdirSync(path.dirname(lockFile))).toEqual([path.basename(lockFile)]);
  }, 30_000);

  it('leaves a gateway of another address alone', async () => {
    const running = startGateway('--port', String(port));
    await running.printed('Press Ctrl+C');
    for (const host of ['0.0.0.0', '::1', '192.0.2.1']) expect(await gateway('stop', '--port', String(port), '--host', host).ended).toMatchObject({ code: 1 });
    expect(running.process.exitCode).toBeNull();
  }, 30_000);

  it('ends the gateway of a file, and says how when GATEWAY_PORT names another', async () => {
    const file = path.join(home, 'other.yaml');
    fs.writeFileSync(file, `gateway: { port: ${port} }\nagents: { helper: { instructions: You help. } }\nchannels: {}\n`);
    const running = gateway('start', '--config', file);
    await running.printed('Press Ctrl+C');
    expect(await gateway('status', '--config', file).ended).toMatchObject({ code: 0 });
    const other = await start(cli, ['gateway', 'start', '--config', file], { GATEWAY_PORT: '9000' }).ended;
    expect(other.err).toContain(`gateway stop --port ${port}\n`);
    expect(await gateway('stop', '--config', file).ended).toMatchObject({ code: 0, out: `Gateway stopped (PID ${running.process.pid})\n` });
  }, 30_000);

  it('uses only the configured address for status and stop after a channel edit is invalid', async () => {
    const running = startGateway('--port', String(port), '--no-watch');
    await running.printed('Press Ctrl+C');

    const file = path.join(home, 'gateway.yaml');
    fs.writeFileSync(path.join(home, 'address.yaml'), 'gateway: { host: 127.0.0.1, port: "${TEST_GATEWAY_ADDRESS_PORT}" }\n');
    fs.writeFileSync(file, '$include: address.yaml\nagents: { helper: { instructions: You help. } }\nchannels: { telegram: {} }\n');
    const env = { TEST_GATEWAY_ADDRESS_PORT: String(port), GATEWAY_PORT: '9000' };

    expect(await start(cli, ['gateway', 'start', '--config', file, '--no-watch'], env).ended)
      .toMatchObject({ code: 1, err: expect.stringContaining('channels.telegram has no token.') });
    const status = await start(cli, ['gateway', 'status', '--config', file, '--json'], env).ended;
    expect(status).toMatchObject({ code: 0, err: '' });
    expect(JSON.parse(status.out)).toMatchObject({ port, reachable: true, pid: running.process.pid });
    expect(await start(cli, ['gateway', 'stop', '--config', file], env).ended)
      .toMatchObject({ code: 0, out: `Gateway stopped (PID ${running.process.pid})\n`, err: '' });
    expect(await running.ended).toMatchObject({ code: 0, signal: null });
  }, 30_000);

  it('does not take a gateway that has only IPv6 addresses for one of 127.0.0.1', async () => {
    const lines = [process.pid, '::', port, Math.floor(Date.now() / 1000), '', ''];
    fs.mkdirSync(path.dirname(lockFile), { recursive: true });
    fs.writeFileSync(path.join(path.dirname(lockFile), `gateway-__-${port}.pid`), lines.join('\n'));
    expect(await gateway('stop', '--port', String(port)).ended).toMatchObject({ code: 1, err: expect.stringContaining('No gateway PID lock found') });
  }, 30_000);

  it('knows the port that the system chose', async () => {
    const running = startGateway('--json', '--port', '0');
    await running.printed('\n');
    const { port: chosen } = new URL(JSON.parse(running.output).url);
    expect(fs.readdirSync(path.join(home, '.praisonai'))).toEqual([`gateway-127_0_0_1-${chosen}.pid`]);
    expect(await gateway('stop', '--port', chosen).ended).toMatchObject({ code: 0, out: `Gateway stopped (PID ${running.process.pid})\n` });
  }, 30_000);

  it('releases the address when the start fails, and starts where no file can be written', async () => {
    const blocker = net.createServer();
    await new Promise<void>((done) => blocker.listen(port, '127.0.0.1', done));
    const failed = await startGateway('--port', String(port)).ended;
    await new Promise((done) => blocker.close(done));
    expect(failed).toMatchObject({ code: 1, err: expect.stringContaining('EADDRINUSE') });
    expect(fs.existsSync(lockFile)).toBe(false);

    fs.rmSync(path.dirname(lockFile), { recursive: true });
    fs.writeFileSync(path.dirname(lockFile), '');
    const running = startGateway('--port', String(port));
    await running.printed('Press Ctrl+C');
    expect(running.output.match(/Note: "gateway stop" will not find this gateway\. E\w+: /g)).toHaveLength(1);
    running.process.kill('SIGTERM');
    expect((await running.ended).code).toBe(0);
  }, 30_000);

  it('refuses what is no port', async () => {
    expect(await gateway('stop', '--port', '0').ended).toMatchObject({ code: 1, err: 'Error: --port must be a number from 1 to 65535\n' });
    expect(await start(cli, ['gateway', 'stop'], { GATEWAY_PORT: 'x' }).ended).toMatchObject({ code: 1, err: 'Error: GATEWAY_PORT must be a number from 1 to 65535\n' });
    expect(await gateway('stop', 'now').ended).toMatchObject({ code: 2 });
    expect(await gateway('start', '--force').ended).toMatchObject({ code: 2 });
  }, 30_000);
});

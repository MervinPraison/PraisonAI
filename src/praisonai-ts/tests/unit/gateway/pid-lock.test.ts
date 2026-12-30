/** The file that says which process is the gateway: the one of the Python gateway. */
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { elapsedSeconds, GatewayPIDLock, isSameProcess, isStillRunning } from '../../../src/gateway/pid-lock';
import { bundle, startScript, type Child } from '../../helpers/bundle';

const now = () => Date.now() / 1000;
let folder: string;
let file: string;
let sleeper: Child;
/** A process that lives as long as the tests do, and is no gateway. */
let alive: number;
/** The id of a process that ended. */
let dead: number;

beforeAll(async () => {
  dead = Number(execFileSync(process.execPath, ['-p', 'process.pid']));
  const scripts = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-sleep-'));
  sleeper = startScript(bundle("console.log('up'); setInterval(() => {}, 1000)", path.join(scripts, 'sleep.js')), [], {});
  await sleeper.printed('up');
  fs.rmSync(scripts, { recursive: true });
  alive = sleeper.process.pid!;
});
afterAll(async () => {
  sleeper.process.kill('SIGKILL');
  await sleeper.ended;
});
beforeEach(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-lock-'));
  file = path.join(folder, 'gateway-127_0_0_1-8765.pid');
});
afterEach(() => fs.rmSync(folder, { recursive: true, force: true }));

const lock = () => new GatewayPIDLock({ lockDir: folder });
/** When a process began, in seconds since 1970. */
const startOf = (pid: number) => now() - elapsedSeconds(execFileSync('ps', ['-o', 'etime=', '-p', String(pid)], { encoding: 'utf8' }));
/** A file as Python writes it. */
const write = (pid: number | string, { at = now(), created = '' as number | string, more = '' } = {}) =>
  fs.writeFileSync(file, `${pid}\n127.0.0.1\n8765\n${Math.floor(at)}\n${created}\n${more}`);
const old = (name: string) => fs.utimesSync(name, now() - 60, now() - 60);

it('tells when the system does not say since when a process runs', async () => {
  const { platform, env: { PATH } } = process;
  const info = { pid: alive, host: '127.0.0.1', port: 1, timestamp: now() };
  Object.defineProperty(process, 'platform', { value: 'freebsd' });
  process.env.PATH = folder;
  try {
    expect(await isSameProcess(info)).toBeUndefined();
    expect(await isStillRunning(info)).toBe(true);
    expect(await isSameProcess({ ...info, pid: dead })).toBe(false);
  } finally {
    Object.defineProperty(process, 'platform', { value: platform });
    process.env.PATH = PATH;
  }
});

describe('GatewayPIDLock', () => {
  it('writes the five lines of Python, and removes the file again', async () => {
    const own = lock();
    expect(own.lockFile).toBe(file);
    expect(await own.getLockInfo()).toBeUndefined();
    expect(await own.acquireLock()).toBe(true);
    const lines = fs.readFileSync(file, 'utf8').split('\n');
    expect(lines.slice(0, 3)).toEqual([String(process.pid), '127.0.0.1', '8765']);
    expect(Math.abs(Number(lines[3]) - now())).toBeLessThan(60);
    expect(lines[5]).toBe(''); // Python reads a certificate here.
    expect(await own.getLockInfo()).toMatchObject({ pid: process.pid, host: '127.0.0.1', port: 8765, timestamp: Number(lines[3]), isRunning: true });
    expect(fs.readdirSync(folder)).toEqual([path.basename(file)]);
    expect(await own.acquireLock()).toBe(true); // The same process may ask again.
    own.releaseLock();
    expect(fs.readdirSync(folder)).toEqual([]);
    own.releaseLock();
  });

  it('names the file after the address', () => {
    const name = (host: string, port = 1) => path.basename(new GatewayPIDLock({ lockDir: folder, host, port }).lockFile);
    expect(name('::1', 9000)).toBe('gateway-__1-9000.pid');
    expect(name('0.0.0.0')).toBe('gateway-0_0_0_0-1.pid');
    expect(name('../../etc')).toBe('gateway-______etc-1.pid');
    expect(new GatewayPIDLock().lockFile).toBe(path.join(os.homedir(), '.praisonai', path.basename(file)));
  });

  it('is refused while another process holds it, and leaves its file alone', async () => {
    write(alive);
    const mine = lock();
    expect(await mine.acquireLock()).toBe(false);
    mine.releaseLock();
    expect(await mine.clearStale()).toBe(false);
    expect(await mine.getLockInfo()).toMatchObject({ pid: alive, isRunning: true });
  });

  it('takes over the file of a process that ended', async () => {
    write(dead);
    expect(await lock().getLockInfo()).toMatchObject({ pid: dead, isRunning: false });
    expect(await lock().acquireLock()).toBe(true);
    expect(await lock().getLockInfo()).toMatchObject({ pid: process.pid, isRunning: true });
    write(dead);
    expect(await lock().clearStale()).toBe(true);
    expect(fs.existsSync(file)).toBe(false);
    expect(await lock().clearStale()).toBe(true);
  });

  it('tells a process that only got the number of the gateway from the gateway', async () => {
    // Written long before the process with this number began, without and with the start time of the gateway.
    write(alive, { at: now() - 3600 });
    expect(await lock().getLockInfo()).toMatchObject({ pid: alive, isRunning: false });
    write(alive, { created: now() - 3600 });
    expect(await lock().getLockInfo()).toMatchObject({ createTime: expect.any(Number), isRunning: false });
    expect(await lock().acquireLock()).toBe(true);
    // Also when the number is our own: the first process of a container has the same one after each start.
    lock().releaseLock();
    write(process.pid, { at: now() - 7 * 24 * 3600 });
    const own = lock();
    expect(await own.acquireLock()).toBe(true);
    expect(await own.getLockInfo()).toMatchObject({ pid: process.pid, isRunning: true });
  });

  it('does not take the time of a Python file more exactly than it can', async () => {
    const seconds = startOf(alive);
    write(alive, { at: now(), created: seconds + 0.5 });
    expect((await lock().getLockInfo())?.isRunning).toBe(true);
    write(alive, { at: now(), created: seconds - 5 });
    expect((await lock().getLockInfo())?.isRunning).toBe(false);
  });

  if (process.platform === 'linux') it('is not misled by a clock that was set after the start', async () => {
    await lock().acquireLock();
    const lines = fs.readFileSync(file, 'utf8').split('\n');
    lines[3] = '86400';
    lines[4] = '86399.5';
    fs.writeFileSync(file, lines.join('\n'));
    expect((await lock().getLockInfo())?.isRunning).toBe(true);
    lines[6] = lines[6].replace(/^[^:]*/, 'another-boot');
    fs.writeFileSync(file, lines.join('\n'));
    expect((await lock().getLockInfo())?.isRunning).toBe(false);
  });

  it('knows when a process began, in each way there is', async () => {
    const { platform } = process;
    const entry = { host: '127.0.0.1', port: 8765, timestamp: Math.floor(now()) };
    Object.defineProperty(process, 'platform', { value: 'freebsd' }); // `ps`, as on macOS
    try {
      for (const [pid, createTime] of [[alive, startOf(alive)], [process.pid, now() - process.uptime()]]) {
        expect(await isStillRunning({ ...entry, pid, createTime })).toBe(true);
        expect(await isStillRunning({ ...entry, pid, createTime: createTime - 60 })).toBe(false);
      }
      expect(await isStillRunning({ ...entry, pid: dead })).toBe(false);
      write(alive, { at: now() - 3600 });
      expect((await lock().getLockInfo())?.isRunning).toBe(false);
      expect(await lock().acquireLock()).toBe(true);
      expect(fs.readFileSync(file, 'utf8').split('\n').slice(4)).toEqual(['', '', '', '']);
    } finally {
      Object.defineProperty(process, 'platform', { value: platform });
    }
    expect(['00:07', '01:02:03', '    2-03:04:05\n'].map(elapsedSeconds)).toEqual([7, 3723, 183845]);
  });

  it('never reads a number that stands for several processes', async () => {
    for (const pid of ['0', '-1', '-7', '1e3', '4294967297', 'x']) {
      write(pid);
      expect(await lock().getLockInfo()).toBeUndefined();
    }
  });

  it('goes on when Python removes the old file at the same moment', async () => {
    write(dead);
    const real = jest.requireActual<typeof fs>('fs');
    const { readFileSync } = real;
    let reads = 0;
    const read = jest.spyOn(real, 'readFileSync').mockImplementation(((name: string, ...more: [any]) => {
      const text = readFileSync(name, ...more);
      if (name === file && ++reads === 2) fs.unlinkSync(file); // Between the look and the removal.
      return text;
    }) as never);
    try {
      expect(await lock().acquireLock()).toBe(true);
    } finally {
      read.mockRestore();
    }
    expect(await lock().getLockInfo()).toMatchObject({ pid: process.pid });
  });

  it('replaces a file that cannot be read, but waits for one that is being written', async () => {
    for (const text of ['', 'x', '\n\n\n\n', '12\n127.0.0.1']) {
      fs.writeFileSync(file, text);
      old(file);
      const own = lock();
      expect(await own.acquireLock()).toBe(true);
      own.releaseLock();
    }
    fs.writeFileSync(file, '');
    const claim = lock().acquireLock();
    write(alive); // The other process goes on writing.
    expect(await claim).toBe(false);
  });

  it('goes on when a process ended while it removed an old file', async () => {
    write(dead);
    fs.writeFileSync(`${file}.stale`, '');
    old(`${file}.stale`);
    expect(await lock().acquireLock()).toBe(true);
    expect(fs.readdirSync(folder)).toEqual([path.basename(file)]);
  });

  it('works where a file cannot have two names', async () => {
    const link = jest.spyOn(jest.requireActual<typeof fs>('fs'), 'linkSync').mockImplementation(() => { throw Object.assign(new Error('no links'), { code: 'EPERM' }); });
    try {
      expect(await lock().acquireLock()).toBe(true);
      expect(await lock().getLockInfo()).toMatchObject({ pid: process.pid, isRunning: true });
      write(alive);
      expect(await lock().acquireLock()).toBe(false);
    } finally {
      link.mockRestore();
    }
  });

  it('says that it cannot write, and still sees who holds it', async () => {
    const nowhere = new GatewayPIDLock({ lockDir: path.join(file, 'folder') });
    fs.writeFileSync(file, '');
    await expect(nowhere.acquireLock()).rejects.toMatchObject({ code: expect.stringMatching(/ENOTDIR|ENOENT|EEXIST/) });
    expect(await nowhere.getLockInfo()).toBeUndefined();
    nowhere.releaseLock();
  });

  it('does not hang on something else with that name', async () => {
    fs.mkdirSync(file);
    await expect(lock().acquireLock()).rejects.toMatchObject({ code: 'EISDIR' });
    expect(await lock().clearStale()).toBe(false);
  });

  it('leaves the file of the next gateway alone', async () => {
    const own = lock();
    await own.acquireLock();
    write(alive);
    own.releaseLock();
    expect((await own.getLockInfo())?.pid).toBe(alive);
  });

  it.each(['no file', 'the file of a process that ended'])('lets one of ten processes win: %s', async (before) => {
    const script = bundle(`
      const { GatewayPIDLock } = require('./src/gateway/pid-lock');
      console.log('ready');
      process.stdin.once('data', async () => {
        console.log(await new GatewayPIDLock({ lockDir: process.argv[2] }).acquireLock() ? 'won' : 'lost');
        process.stdin.once('data', () => process.exit());
      });`, path.join(folder, 'claim.js'));
    if (before !== 'no file') write(dead);
    const claims = Array.from({ length: 10 }, () => startScript(script, [folder], {}));
    try {
      await Promise.all(claims.map((one) => one.printed('ready')));
      claims.forEach((one) => one.process.stdin!.write('go\n'));
      await Promise.all(claims.map((one) => Promise.race([one.printed('won'), one.printed('lost')])));
      const winners = claims.filter((one) => one.output.includes('won'));
      expect(winners).toHaveLength(1);
      expect((await lock().getLockInfo())?.pid).toBe(winners[0].process.pid);
      expect(fs.readdirSync(folder).sort()).toEqual(['claim.js', path.basename(file)]);
    } finally {
      claims.forEach((one) => one.process.kill('SIGKILL'));
      await Promise.all(claims.map((one) => one.ended));
    }
  }, 30_000);
});

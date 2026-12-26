import { spawn, spawnSync, type ChildProcess } from 'child_process';
import * as esbuild from 'esbuild';
import { mkdtempSync, readFileSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join, resolve } from 'path';
import { openWithAnyDriver } from '../../../src/db/sqlite-driver';
import { SQLiteKanbanStore } from '../../../src/kanban';
import { hasPython, inPython, pythonEnv } from './python';

let dir: string;
let file: string;
let board: SQLiteKanbanStore;
const ready = async () => (await board.createTask({ title: 'a', status: 'ready' })).id;
/** The id of a process that has ended. */
const gone = () => spawnSync(process.execPath, ['-e', '']).pid;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'praison-kanban-'));
  file = join(dir, 'kanban.db');
  board = new SQLiteKanbanStore({ path: file });
});
afterEach(async () => {
  await board.close();
  rmSync(dir, { recursive: true, force: true });
});

it('a ready task is claimed by one worker, for a time', async () => {
  const id = await ready();
  expect(await Promise.all(['w1', 'w2', 'w3'].map((worker) => board.claimTask(id, worker)))).toEqual([true, false, false]);
  const task = (await board.getTask(id))!;
  expect(task).toMatchObject({ status: 'running', claim_lock: 'w1', worker_pid: process.pid });
  expect(Date.parse(task.claim_expires!) - Date.parse(task.last_heartbeat_at!)).toBeGreaterThan(890_000);
  expect(await board.claimTask((await board.createTask({ title: 'waits' })).id, 'w1')).toBe(false);
  expect(await board.claimTask('task_none', 'w1')).toBe(false);
  await expect(board.claimTask(id, 'w1', { ttlSeconds: NaN })).rejects.toThrow('ttlSeconds');
});

it('a heartbeat is for the worker that has the task', async () => {
  const id = await ready();
  await board.claimTask(id, 'w1', { ttlSeconds: 1 });
  const before = (await board.getTask(id))!.claim_expires;
  expect([await board.heartbeat(id, 'w2'), await board.heartbeat(id, 'w1')]).toEqual([false, true]);
  expect((await board.getTask(id))!.claim_expires).toBe(before);
  expect(await board.heartbeat(id, 'w1', { ttlSeconds: 900 })).toBe(true);
  expect((await board.getTask(id))!.claim_expires! > before!).toBe(true);
});

it('a task that its worker gives back can be taken by another', async () => {
  const id = await ready();
  await board.claimTask(id, 'w1');
  expect([await board.releaseClaim(id, 'w2'), await board.releaseClaim(id, 'w1')]).toEqual([false, true]);
  expect(await board.claimTask(id, 'w2')).toBe(true);
});

it('a worker that lost its task cannot finish it', async () => {
  const id = await ready();
  await board.claimTask(id, 'w1');
  await board.moveTask(id, 'ready'); // by a person
  await board.claimTask(id, 'w2');
  await expect(board.moveTask(id, 'done', { workerId: 'w1' })).rejects.toThrow(`Task ${id} is no longer with worker w1`);
  expect(await board.moveTask(id, 'done', { workerId: 'w2' })).toMatchObject({ status: 'done', claim_lock: null });
});

it('a blocked task can be claimed again after somebody made it ready', async () => {
  const id = await ready();
  await board.claimTask(id, 'w1');
  await board.moveTask(id, 'blocked');
  await board.moveTask(id, 'ready');
  expect(await board.claimTask(id, 'w2')).toBe(true);
});

describe('a claim whose time is over', () => {
  const over = { ttlSeconds: 0.001 };
  const claimed = async (options: { ttlSeconds?: number; workerPid?: number | null }) => {
    const id = await ready();
    await board.claimTask(id, 'w1', options);
    while (Date.parse((await board.getTask(id))!.claim_expires!) >= Date.now() && options.ttlSeconds! < 1) await new Promise(setImmediate);
    return id;
  };

  it('goes back when the process is dead, or there is none to ask', async () => {
    const ids = [await claimed({ ...over, workerPid: gone() }), await claimed({ ...over, workerPid: null })];
    expect(await board.reclaimStaleClaims()).toEqual(ids);
    expect(await board.getTask(ids[0])).toMatchObject({ status: 'ready', claim_lock: null, worker_pid: null, claim_expires: null });
    expect((await board.listEvents())[1]).toMatchObject({ event_type: 'reclaimed', data: { worker_id: 'w1', reason: 'dead' } });
    expect(await board.reclaimStaleClaims()).toEqual([]);
  });

  it('stays while the worker lives, and goes back when it is silent too long', async () => {
    const id = await claimed(over);
    expect(await board.reclaimStaleClaims()).toEqual([]);
    expect(await board.reclaimStaleClaims({ staleTimeoutSeconds: 0 })).toEqual([id]);
    expect((await board.listEvents())[0].data.reason).toBe('stale_heartbeat');
  });

  it('is not looked at before', async () => {
    await claimed({ ttlSeconds: 900, workerPid: gone() });
    expect(await board.reclaimStaleClaims({ staleTimeoutSeconds: 0 })).toEqual([]);
  });
});

(hasPython ? it : it.skip)('Python sees the claims of JavaScript, and gives them back', async () => {
  const [mine, dead, unblocked] = [await ready(), await ready(), await ready()];
  await board.claimTask(mine, 'js');
  await board.claimTask(dead, 'js', { ttlSeconds: 0.001, workerPid: gone() });
  await board.claimTask(unblocked, 'js');
  await board.moveTask(unblocked, 'blocked');
  expect(inPython(file, `
board.move_task("${unblocked}", "ready")
result = [board.claim_task("${mine}", "py"), board.reclaim_stale_claims(), board.claim_task("${dead}", "py"), board.claim_task("${unblocked}", "py")]`))
    .toEqual([false, [dead], true, true]);
  expect(await board.heartbeat(dead, 'py')).toBe(true);
});

it(`ten processes ${hasPython ? 'in Python and JavaScript ' : ''}do a hundred tasks, each once, though four are killed`, async () => {
  const node = join(dir, 'worker.cjs');
  esbuild.buildSync({
    entryPoints: [join(__dirname, 'worker.ts')], outfile: node, bundle: true, platform: 'node', external: ['better-sqlite3'], supported: { 'dynamic-import': false },
  });
  const ids = await Promise.all(Array.from({ length: 100 }, (_, i) => board.createTask({ title: `${i}`, status: 'ready' }))).then((tasks) => tasks.map(({ id }) => id));

  const workers: ChildProcess[] = [];
  const line = (worker: ChildProcess) => new Promise<string>((given, failed) => {
    worker.stdout!.once('data', (text) => given(String(text).trim()));
    worker.once('exit', (code) => failed(new Error(`a worker ended with ${code}`)));
  });
  try {
    // The first four stop with a task in their hands, after 0, 1, 2 and 3 others.
    for (let i = 0; i < 10; i++) {
      const args = [file, `w${i}`, String(i < 4 ? i : -1)];
      workers.push(hasPython && i % 2 ? spawn('python3', [join(__dirname, 'worker.py'), ...args], { stdio: ['pipe', 'pipe', 'inherit'], env: pythonEnv })
        : spawn(process.execPath, [node, ...args], { stdio: ['pipe', 'pipe', 'inherit'], env: { ...process.env, NODE_PATH: resolve(__dirname, '../../../node_modules') } }));
    }
    await Promise.all(workers.map(line));
    const held = await Promise.all(workers.slice(0, 4).map(async (worker) => {
      const holding = line(worker);
      worker.stdin!.write('go\n');
      return (await holding).replace('holding ', '');
    }));
    const ended = workers.map((worker) => new Promise((resolve) => worker.once('exit', (code, signal) => resolve(code ?? signal))));
    workers.forEach((worker, i) => (i < 4 ? worker.kill('SIGKILL') : worker.stdin!.write('go\n')));
    expect(await Promise.all(ended)).toEqual([...Array(4).fill('SIGKILL'), ...Array(6).fill(0)]);

    const done = readFileSync(`${file}.log`, 'utf8').trim().split('\n');
    expect(done.sort()).toEqual([...ids].sort());
    const { connection } = await openWithAnyDriver(file);
    const tasksOf = (type: string) => connection.prepare('SELECT task_id, data FROM task_events WHERE event_type = ?').all(type);
    expect(tasksOf('claimed')).toHaveLength(104);
    expect(tasksOf('reclaimed').map(({ task_id }) => task_id).sort()).toEqual(held.sort());
    expect(tasksOf('moved').filter(({ data }) => JSON.parse(data).new_status === 'done')).toHaveLength(100);
    connection.close();
  } finally {
    workers.forEach((worker) => worker.kill('SIGKILL'));
  }
}, 60_000);

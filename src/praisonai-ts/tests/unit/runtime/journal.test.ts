/** The record of a durable run: what one process wrote, another can read. */
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { openWithAnyDriver, type SqliteConnection } from '../../../src/db/sqlite-driver';
import { RunJournal, type JournalEvent, type JournalKind } from '../../../src/runtime';
import { childPrograms, type Programs } from '../../helpers/child-program';

let dir: string;
let file: string;
const open: RunJournal[] = [];
const journal = (path = file) => {
  const one = new RunJournal(path);
  open.push(one);
  return one;
};
const event = (seq: number, kind: JournalKind, payload: Record<string, unknown> = {}, runId = 'r1'): JournalEvent => ({ runId, seq, kind, payload });
const steps = (events: JournalEvent[]) => events.map(({ seq, kind, payload }) => [seq, kind, payload]);
const unixOnly = process.platform === 'win32' ? it.skip : it;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'journal-'));
  file = join(dir, 'runs', 'journal.db');
});
afterEach(async () => {
  await Promise.all(open.splice(0).map((one) => one.close()));
  rmSync(dir, { recursive: true, force: true });
});

/** Both, when both are there: a file written by one is read by the other. */
const drivers = ['better-sqlite3', ...(Number(process.versions.node.split('.')[0]) >= 23 || /^22\.(?:1[3-9]|[2-9]\d)\./.test(process.versions.node) ? ['node'] : [])];

describe.each(drivers)('with the driver %s', (driver) => {
  beforeEach(() => { process.env.PRAISONAI_SQLITE_DRIVER = driver; });
  afterEach(() => { delete process.env.PRAISONAI_SQLITE_DRIVER; });

  it('keeps a run, its checkpoint and its end', async () => {
    const one = journal();
    expect(await one.runMeta('r1')).toBeUndefined();
    await one.openRun('r1', { agent: 'Shop', task: 'Pay the bill', metadata: { version: 1 } });
    const begun = (await one.runMeta('r1'))!;
    expect(begun).toEqual({
      runId: 'r1', agent: 'Shop', task: 'Pay the bill', status: 'running', outcome: undefined, checkpointId: undefined,
      createdAt: expect.any(Number), updatedAt: begun.createdAt, attempts: 1, metadata: { version: 1 },
    });
    // Seconds, as in Python.
    expect(Math.abs(begun.createdAt - Date.now() / 1000)).toBeLessThan(60);

    await one.setCheckpoint('r1', 'abc');
    await one.closeRun('r1', 'failed');
    expect(await one.runMeta('r1')).toMatchObject({ status: 'failed', outcome: 'failed', checkpointId: 'abc' });
    await one.closeRun('r1', 'the user left');
    expect(await one.runMeta('r1')).toMatchObject({ status: 'done', outcome: 'the user left' });
    await one.closeRun('r1');
    expect(await one.runMeta('r1')).toMatchObject({ status: 'done', outcome: 'done' });

    await one.openRun('r1', { agent: 'Other', task: 'Other' });
    expect(await one.runMeta('r1')).toMatchObject({ status: 'running', agent: 'Shop', task: 'Pay the bill', checkpointId: 'abc', createdAt: begun.createdAt });
    await one.openRun('r1', { checkpointId: 'def' });
    expect(await one.runMeta('r1')).toMatchObject({ checkpointId: 'def' });

    // What is noted is added to what is there, and is as well there when the run has ended.
    await one.note('r1', { attempts: 2, last_error: 'down' });
    expect(await one.runMeta('r1')).toMatchObject({ attempts: 2, lastError: 'down', metadata: { version: 1, attempts: 2 } });
    await one.note('r1', { last_error: undefined });
    await one.closeRun('r1', 'succeeded', { answer: null });
    const { lastError, answer, metadata } = (await one.runMeta('r1'))!;
    expect({ lastError, answer, metadata }).toEqual({ lastError: undefined, answer: null, metadata: { version: 1, attempts: 2, answer: null } });
    await one.note('nobody', { x: 1 });
    expect(await one.runMeta('nobody')).toBeUndefined();
  });

  it('gives the events by number, then in the order they were written', async () => {
    const one = journal();
    await one.append(event(1, 'tool_result', { result: 'b' }));
    await one.append(event(0, 'model_decision', { message: 'x' }));
    await one.append(event(0, 'tool_call', { name: 'pay' }));
    await one.append([event(0, 'tool_result', { result: 'a' }), event(0, 'iteration', { index: 0 }), event(7, 'iteration', { index: 7 })]);
    // The same step again: the new payload in the old place.
    await one.append(event(0, 'model_decision', { message: 'y' }));
    await one.append(event(0, 'tool_call', { name: 'other' }, 'r2'));
    expect(steps(await one.events('r1'))).toEqual([
      [0, 'model_decision', { message: 'y' }], [0, 'tool_call', { name: 'pay' }], [0, 'tool_result', { result: 'a' }], [0, 'iteration', { index: 0 }],
      [1, 'tool_result', { result: 'b' }], [7, 'iteration', { index: 7 }],
    ]);
    expect(await one.lastIteration('r1')).toBe(7);
    expect(await one.lastIteration('r2')).toBeUndefined();
    await expect(one.append(event(1, 'answer' as JournalKind))).rejects.toThrow("Unknown kind of journal event 'answer'");
  });

  it('writes all events of a list or none, and can refuse one that is there', async () => {
    const one = journal();
    await one.append(event(1, 'tool_call', { by: 'first' }));
    await expect(one.append([event(0, 'tool_call'), event(1, 'tool_call', { by: 'second' })], true)).rejects.toMatchObject({ message: expect.stringMatching(/UNIQUE/) });
    expect(steps(await one.events('r1'))).toEqual([[1, 'tool_call', { by: 'first' }]]);
    // The file is not left in a transaction.
    await one.append(event(0, 'tool_call'), true);
    expect(await one.events('r1')).toHaveLength(2);
  });

  it('lists the runs that did not end, oldest first, and forgets one that is deleted', async () => {
    const one = journal();
    for (const id of ['a', 'b', 'c', 'd']) await one.openRun(id, { task: id });
    await one.closeRun('b', 'succeeded');
    await one.append(event(0, 'tool_call', {}, 'c'));
    expect(await one.interruptedRuns()).toEqual(['a', 'c', 'd']);
    await one.deleteRun('c');
    expect(await one.interruptedRuns()).toEqual(['a', 'd']);
    expect(await one.runMeta('c')).toBeUndefined();
    expect(await one.events('c')).toEqual([]);
  });

  it('takes two journals on one file at the same time, and one that was closed', async () => {
    const one = journal();
    const two = journal();
    await Promise.all([one, two].flatMap((each, at) => Array.from({ length: 20 }, (_, seq) => each.append(event(seq * 2 + at, 'tool_call', { at })))));
    expect(await two.events('r1')).toEqual(await one.events('r1'));
    expect(await one.events('r1')).toHaveLength(40);
    await one.close();
    await one.close();
    expect(await one.events('r1')).toHaveLength(40);
  });

  it('gives a run to one at a time', async () => {
    const one = journal();
    const two = journal();
    await one.openRun('r1');
    await one.openRun('r2');
    const release = await one.claim('r1');
    expect(await two.claim('r1')).toBeUndefined();
    expect(await one.claim('r1')).toBeUndefined();
    // Somebody works on it, so it was not interrupted.
    expect(await two.interruptedRuns()).toEqual(['r2']);
    release!(false);
    release!(true);
    expect(await two.interruptedRuns()).toEqual(['r1', 'r2']);
    (await two.claim('r1'))!(true);
    expect(readdirSync(`${file}-locks`)).toEqual([]);
  });

  it('finds every run that did not end, however many look or take one at once', async () => {
    const all = [journal(), journal(), journal()];
    await all[0].openRun('r1');
    await all[0].openRun('r2');
    for (const id of ['r1', 'r2']) (await all[0].claim(id))!(false);
    for (let i = 0; i < 10; i++) {
      expect(await Promise.all(all.map((one) => one.interruptedRuns()))).toEqual(all.map(() => ['r1', 'r2']));
      const [release] = await Promise.all([all[0].claim('r1'), all[1].interruptedRuns(), all[2].interruptedRuns()]);
      release!(false);
    }
  });

  it('removes a run without a trace, and all that ended before a time', async () => {
    const one = journal();
    for (const id of ['old', 'open', 'new']) {
      await one.openRun(id, { task: `TASK-${id}.` });
      await one.append(event(0, 'tool_result', { result: `RESULT-${id}.` }, id));
    }
    await one.closeRun('old', 'succeeded');
    const between = new Date((await one.runMeta('old'))!.updatedAt * 1000 + 1);
    while (Date.now() <= between.getTime()) await new Promise(setImmediate);
    await one.closeRun('new', 'failed');
    expect(await one.deleteEndedRuns(between)).toBe(1);
    expect([await one.runMeta('old'), await one.events('old')]).toEqual([undefined, []]);
    expect(await one.events('new')).toHaveLength(1);
    expect(await one.deleteEndedRuns()).toBe(1);
    expect(await one.deleteEndedRuns()).toBe(0);
    expect((await one.runMeta('open'))?.status).toBe('running');
    await one.close();
    const left = readdirSync(join(dir, 'runs')).filter((name) => name.startsWith('journal.db') && !name.endsWith('-locks'))
      .map((name) => readFileSync(join(dir, 'runs', name), 'latin1')).join();
    expect(['TASK-old', 'RESULT-old', 'TASK-new', 'RESULT-new'].filter((text) => left.includes(text))).toEqual([]);
    expect(left).toContain('RESULT-open');
  });

  it('keeps an ended run that is opened again while the ended ones are removed', async () => {
    const one = new RunJournal(file);
    await one.openRun('r1', { task: 'x' });
    await one.closeRun('r1', 'failed');
    const removed = one.deleteEndedRuns();
    await one.openRun('r1', { task: 'x' });
    await removed;
    expect((await one.runMeta('r1'))?.status).toBe('running');
    await one.close();
  });

  it('reads a file that Python made', async () => {
    mkdirSync(join(dir, 'runs'));
    const { connection } = await openWithAnyDriver(file);
    connection.exec(PYTHON_SCHEMA);
    fill(connection);
    connection.close();
    const one = journal();
    expect(await one.interruptedRuns()).toEqual(['p1']);
    expect(await one.runMeta('p1')).toEqual({
      runId: 'p1', agent: 'coder', task: 'Zürich', status: 'running', outcome: undefined, checkpointId: undefined,
      createdAt: 1766700000.25, updatedAt: 1766700001.5, attempts: 1, metadata: { version: 1, explicit_resume: false },
    });
    expect(steps(await one.events('p1'))).toEqual([
      [0, 'tool_call', { name: 'pay', args: { amount: 5, rate: null, note: 'NaN "is" text' } }], [0, 'tool_result', { result: ['ok'] }], [1, 'tool_call', {}],
    ]);
  });
});

/** As `runtime/journal.py` writes it. */
const PYTHON_SCHEMA = `
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    agent TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'running',
    outcome TEXT,
    checkpoint_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS journal (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (run_id, seq, kind)
);
CREATE INDEX IF NOT EXISTS idx_journal_run ON journal(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);`;

function fill(connection: SqliteConnection): void {
  connection.prepare('INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)')
    .run('p1', 'coder', 'Zürich', 'running', null, null, 1766700000.25, 1766700001.5, '{"version": 1, "explicit_resume": false}');
  const add = connection.prepare('INSERT INTO journal VALUES (?, ?, ?, ?, ?)');
  // `json.dumps(float('nan'))` gives a word that is not JSON.
  add.run('p1', 0, 'tool_call', '{"name": "pay", "args": {"amount": 5, "rate": NaN, "note": "NaN \\"is\\" text"}}', 1);
  add.run('p1', 0, 'tool_result', '{"result": ["ok"]}', 2);
  add.run('p1', 1, 'tool_call', 'broken', 3);
}

it('stores what JSON cannot hold as far as it can', async () => {
  const one = journal();
  const circle: Record<string, unknown> = { name: 'circle', big: 12n };
  circle.self = circle;
  const broken = { get value() { throw new Error('no'); } };
  await one.append(event(0, 'tool_call', { big: 12345678901234567890n, run: () => 1, mark: Symbol('x'), list: [() => 1, 1n], when: new Date(0) }));
  await one.append(event(1, 'tool_call', { circle, broken, kept: 'yes' }));
  expect(steps(await one.events('r1'))).toEqual([
    [0, 'tool_call', { big: '12345678901234567890', list: [null, '1'], when: '1970-01-01T00:00:00.000Z' }],
    [1, 'tool_call', { circle: { name: 'circle', big: '12', self: '[Circular]' }, broken: '[Error: no]', kept: 'yes' }],
  ]);
});

it('keeps nothing in memory, and names the file of Python as its own', async () => {
  const one = journal(':memory:');
  await one.openRun('r1');
  const release = await one.claim('r1');
  expect(await one.interruptedRuns()).toEqual(['r1']);
  release!(true);
  expect(one.path).toBe(':memory:');
  const { PRAISONAI_HOME } = process.env;
  process.env.PRAISONAI_HOME = dir;
  try {
    expect(new RunJournal().path).toBe(join(dir, 'runs', 'journal.db'));
  } finally {
    if (PRAISONAI_HOME === undefined) delete process.env.PRAISONAI_HOME;
    else process.env.PRAISONAI_HOME = PRAISONAI_HOME;
  }
});

unixOnly('makes the file and its folder for the user only, and leaves an existing folder as it is', async () => {
  const one = journal();
  await one.openRun('r1');
  const release = await one.claim('r1');
  const mode = (path: string) => (statSync(path).mode & 0o777).toString(8);
  expect([mode(join(dir, 'runs')), mode(file), mode(`${file}-wal`), mode(`${file}-locks`)]).toEqual(['700', '600', '600', '700']);
  for (const name of readdirSync(`${file}-locks`)) expect(mode(join(`${file}-locks`, name))).toBe('600');
  release!(true);
});

it('says why a file cannot be opened, and tries again', async () => {
  const folder = join(dir, 'taken');
  mkdirSync(folder);
  const one = journal(folder);
  await expect(one.openRun('r1')).rejects.toThrow(/taken/);
  rmSync(folder, { recursive: true });
  await one.openRun('r1');
  expect(await one.interruptedRuns()).toEqual(['r1']);
});

describe('between processes', () => {
  let programs: Programs;
  beforeAll(() => { programs = childPrograms(); });
  afterAll(() => programs.close());

  it.each(drivers)('gives a run back when the process that had it is killed (%s)', async (driver) => {
    const env = { FILE: file, PRAISONAI_SQLITE_DRIVER: driver };
    const first = programs.start(`
      const { RunJournal } = sdk('runtime/journal');
      (async () => {
        const journal = new RunJournal(process.env.FILE);
        await journal.openRun('r1', { task: 'x' });
        await journal.claim('r1');
        await journal.append({ runId: 'r1', seq: 0, kind: 'tool_call', payload: { name: 'pay' } });
        console.log('READY');
        setInterval(() => {}, 1000);
      })();`, env);
    await first.says('READY');
    const one = journal();
    expect(await one.interruptedRuns()).toEqual([]);
    expect(await one.claim('r1')).toBeUndefined();
    await first.kill();
    expect(await one.interruptedRuns()).toEqual(['r1']);
    expect(steps(await one.events('r1'))).toEqual([[0, 'tool_call', { name: 'pay' }]]);
    const release = await one.claim('r1');
    expect(release).toBeDefined();
    release!(true);
  });

  it.each(drivers)('keeps every process but one from a run, also while its lock comes and goes (%s)', async (driver) => {
    const script = `
      const { closeSync, openSync, unlinkSync } = require('fs');
      const { RunJournal } = sdk('runtime/journal');
      const { FILE } = process.env;
      (async () => {
        for (let i = 0; i < 40; i++) {
          const journal = new RunJournal(FILE);
          for (const [run, over] of [['kept', false], ['ends', true]]) {
            const release = await journal.claim(run);
            if (!release) continue;
            // Fails when somebody else is here.
            if (!over) closeSync(openSync(FILE + '.here', 'wx'));
            await new Promise(setImmediate);
            if (!over) unlinkSync(FILE + '.here');
            release(over);
          }
          await journal.interruptedRuns();
          await journal.close();
        }
      })().catch((error) => { console.log(error); process.exit(1); });`;
    await journal().openRun('kept');
    await journal().openRun('ends');
    const ended = await Promise.all([1, 2, 3, 4].map(() => programs.start(script, { FILE: file, PRAISONAI_SQLITE_DRIVER: driver }).ended));
    expect(ended.map(({ code, out }) => ({ code, out }))).toEqual(ended.map(() => ({ code: 0, out: '' })));
  }, 30_000);

  it('lets several processes make and write one new file at the same time, and one of them take a run', async () => {
    const script = `
      const { RunJournal } = sdk('runtime/journal');
      (async () => {
        const journal = new RunJournal(process.env.FILE);
        const own = 'run-' + process.env.WHO;
        await journal.openRun(own, { task: own });
        for (let seq = 0; seq < 25; seq++) await journal.append({ runId: own, seq, kind: 'tool_call', payload: { seq } });
        const taken = await journal.claim('shared');
        console.log(taken ? 'TOOK it' : 'LEFT it');
        setInterval(() => {}, 1000);
      })().catch((error) => { console.log('FAILED', error); process.exit(1); });`;
    const started = [0, 1, 2, 3].map((who) => programs.start(script, { FILE: file, WHO: String(who) }));
    const said = await Promise.all(started.map((one) => Promise.race([one.says('TOOK').then(() => 'took'), one.says('LEFT').then(() => 'left')])));
    await Promise.all(started.map((one) => one.kill()));
    expect(said.sort()).toEqual(['left', 'left', 'left', 'took']);
    const one = journal();
    expect((await one.interruptedRuns()).sort()).toEqual(['run-0', 'run-1', 'run-2', 'run-3']);
    for (const who of [0, 1, 2, 3]) expect(await one.events(`run-${who}`)).toHaveLength(25);
  }, 30_000);
});

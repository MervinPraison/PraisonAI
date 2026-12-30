import { mkdtempSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { SQLiteKanbanStore, type KanbanStatus } from '../../../src/kanban';
import { hasPython, inPython } from './python';

let dir: string;
let file: string;
let board: SQLiteKanbanStore;
const add = async (title: string, status: KanbanStatus = 'todo', more = {}) => (await board.createTask({ title, status, ...more })).id;
const statusOf = async (id: string) => (await board.getTask(id))!.status;

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'praison-kanban-'));
  file = join(dir, 'kanban.db');
  board = new SQLiteKanbanStore({ path: file });
});
afterEach(async () => {
  await board.close();
  rmSync(dir, { recursive: true, force: true });
});

describe('links', () => {
  it('a task waits until all its parents are finished', async () => {
    const [one, two, child] = [await add('one', 'ready'), await add('two', 'ready'), await add('child')];
    expect(await board.linkTasks(one, child)).toMatchObject({ parent_id: one, child_id: child });
    await board.linkTasks(two, child);
    await expect(board.moveTask(child, 'ready')).rejects.toThrow('Cannot move to ready: incomplete parent tasks');
    await board.moveTask(one, 'done');
    expect(await statusOf(child)).toBe('todo');
    await board.moveTask(two, 'archived');
    expect(await statusOf(child)).toBe('ready');
  });

  it('a ready task waits again when it gets a parent that is not finished', async () => {
    const [parent, finished, child] = [await add('parent', 'ready'), await add('finished', 'done'), await add('child', 'ready')];
    await board.linkTasks(finished, child);
    expect(await statusOf(child)).toBe('ready');
    await board.linkTasks(parent, child);
    expect(await board.claimTask(child, 'w1')).toBe(false);
    expect((await board.listTasks({ claimable: true })).map(({ id }) => id)).toEqual([parent]);
  });

  it('a task that is linked after its parents were finished goes on', async () => {
    const [one, two, child] = [await add('one', 'done'), await add('two', 'ready'), await add('child')];
    await board.linkTasks(two, child);
    await board.linkTasks(one, child);
    expect(await statusOf(child)).toBe('todo');
    const late = await add('late');
    await board.linkTasks(one, late);
    expect(await statusOf(late)).toBe('ready');
  });

  it('a task that a worker has waits once it is given back, or its worker is gone', async () => {
    const [parent, released, reclaimed] = [await add('parent', 'ready'), await add('released', 'ready'), await add('reclaimed', 'ready')];
    await board.claimTask(released, 'w1');
    await board.claimTask(reclaimed, 'w1', { workerPid: null, ttlSeconds: 0.001 });
    for (const id of [released, reclaimed]) await board.linkTasks(parent, id);
    expect(await statusOf(released)).toBe('running');
    await board.releaseClaim(released, 'w1');
    await new Promise((resolve) => setTimeout(resolve, 5));
    expect(await board.reclaimStaleClaims()).toEqual([reclaimed]);
    expect([await statusOf(released), await statusOf(reclaimed)]).toEqual(['todo', 'todo']);
    await board.moveTask(parent, 'done');
    expect([await statusOf(released), await statusOf(reclaimed)]).toEqual(['ready', 'ready']);
    // Somebody opens the parent again.
    await board.moveTask(parent, 'todo');
    expect(await board.claimTask(released, 'w2')).toBe(false);
    expect(await board.listTasks({ claimable: true })).toEqual([]);
    await board.moveTask(parent, 'done');
    expect(await board.claimTask(released, 'w2')).toBe(true);
  });

  it('a circle is refused, however long it is', async () => {
    const ids: string[] = [];
    for (let i = 0; i < 15; i++) ids.push(await add(`${i}`));
    for (let i = 1; i < 15; i++) await board.linkTasks(ids[i - 1], ids[i]);
    await expect(board.linkTasks(ids[14], ids[0])).rejects.toThrow('Would create dependency cycle');
    await expect(board.linkTasks(ids[0], ids[0])).rejects.toThrow('Would create dependency cycle');
    await expect(board.linkTasks(ids[0], 'task_none')).rejects.toThrow('Task task_none not found');
  });

  it('are made and removed once', async () => {
    const [parent, child] = [await add('parent'), await add('child')];
    const link = await board.linkTasks(parent, child);
    expect(await board.linkTasks(parent, child)).toEqual(link);
    expect([await board.unlinkTasks(parent, child), await board.unlinkTasks(parent, child)]).toEqual([true, false]);
    expect((await board.listEvents()).filter(({ event_type }) => /link/.test(event_type))).toHaveLength(2);
  });

  it('recomputeReady() leaves tasks without a parent, and those that still wait', async () => {
    const [done, open] = [await add('done', 'done'), await add('open', 'ready')];
    const [blocked, waits, alone] = [await add('blocked', 'blocked'), await add('waits'), await add('alone')];
    await board.linkTasks(done, blocked);
    await board.linkTasks(open, waits);
    expect(await board.recomputeReady()).toEqual([blocked]);
    expect(await board.recomputeReady()).toEqual([]);
    expect([await statusOf(blocked), await statusOf(waits), await statusOf(alone)]).toEqual(['ready', 'todo', 'todo']);
  });

  it.each(['unlink', 'delete'])('promotes a waiting child after its final unfinished parent is removed by %s', async (way) => {
    const [one, two, child, staged] = [
      await add('one', 'ready'), await add('two', 'ready'), await add('child', 'ready'), await add('staged'),
    ];
    await board.linkTasks(one, child);
    await board.linkTasks(two, child);
    const remove = (parent: string) => way === 'unlink' ? board.unlinkTasks(parent, child) : board.deleteTask(parent);

    expect(await remove(one)).toBe(true);
    expect(await statusOf(child)).toBe('todo');
    expect(await remove(two)).toBe(true);
    expect(await statusOf(child)).toBe('ready');
    expect(await statusOf(staged)).toBe('todo');
  });

  it('go with a deleted task', async () => {
    const [parent, child] = [await add('parent'), await add('child')];
    await board.linkTasks(parent, child);
    await board.deleteTask(parent);
    expect(await board.moveTask(child, 'ready')).toMatchObject({ status: 'ready' });
  });
});

it('comments are kept in their order', async () => {
  const id = await add('a');
  const first = await board.addComment(id, 'one');
  await board.addComment(id, 'x'.repeat(200), 'ann');
  expect(await board.getComments(id)).toEqual([first, expect.objectContaining({ author: 'ann', text: 'x'.repeat(200) })]);
  expect(first).toMatchObject({ author: 'agent', task_id: id });
  await expect(board.addComment('task_none', 'x')).rejects.toThrow('Task task_none not found');
});

describe('runs', () => {
  it('are recorded with their result', async () => {
    const id = await add('a');
    const run = await board.recordRun(id, 'failed', { profile: 'w1', error: 'no network' });
    expect(run).toMatchObject({ task_id: id, profile: 'w1', outcome: 'failed', error: 'no network', summary: '', metadata: {} });
    await board.recordRun(id, 'completed', { summary: 'done', metadata: { files: ['a'] } });
    expect((await board.getRuns(id)).map(({ outcome, metadata }) => [outcome, metadata])).toEqual([['failed', {}], ['completed', { files: ['a'] }]]);
    await expect(board.recordRun('task_none', 'failed')).rejects.toThrow('Task task_none not found');
    await expect(board.recordRun(id, 'good' as never)).rejects.toThrow('Unknown outcome "good"');
    expect(await board.getRuns(id)).toHaveLength(2);
  });

  it('that are open can be closed once', async () => {
    const id = await add('a', 'ready');
    const run = await board.startRun(id, 'w1');
    expect(await board.getTask(id)).toMatchObject({ current_run_id: run });
    expect(await board.closeRun(run, 'blocked', { summary: 'waits' })).toMatchObject({ outcome: 'blocked' });
    expect(await board.closeRun(run, 'completed')).toMatchObject({ outcome: 'blocked', summary: 'waits' });
    expect(await board.getTask(id)).toMatchObject({ current_run_id: null });
    expect(await board.closeRun(99, 'completed')).toBeUndefined();
  });

  it('of a worker that is gone are closed as crashed', async () => {
    const id = await add('a', 'ready');
    await board.claimTask(id, 'w1', { ttlSeconds: 0.001, workerPid: null });
    await board.startRun(id, 'w1');
    while ((await board.reclaimStaleClaims()).length === 0);
    expect(await board.getRuns(id)).toMatchObject([{ outcome: 'crashed', error: 'Worker dead; claim reclaimed' }]);
    expect(await board.getTask(id)).toMatchObject({ status: 'ready', current_run_id: null });
  });
});

describe('failures', () => {
  it('block a task at its limit, and count from 0 after a success', async () => {
    const id = await add('a', 'ready');
    await board.claimTask(id, 'w1');
    expect([await board.recordFailure(id), await board.recordFailure(id)]).toEqual([false, false]);
    expect(await board.getTask(id)).toMatchObject({ status: 'running', claim_lock: 'w1', consecutive_failures: 2 });
    await board.recordRun(id, 'completed');
    expect([await board.recordFailure(id), await board.recordFailure(id), await board.recordFailure(id, { error: 'x' })]).toEqual([false, false, true]);
    expect(await board.getTask(id)).toMatchObject({ status: 'blocked', claim_lock: null, consecutive_failures: 3 });
    expect((await board.listEvents())[0]).toMatchObject({ event_type: 'circuit_broken', data: { error: 'x', max_retries: 3 } });
  });

  it.each(['open', 'failed'] as const)('retains a newer reported failure when its attempt is %s', async (outcome) => {
    const id = await add('a', 'ready');
    const older = await board.startRun(id);
    const newer = await board.startRun(id);
    await board.recordFailure(id);
    if (outcome === 'failed') await board.closeRun(newer, outcome);

    await board.closeRun(older, 'completed');
    expect(await board.getTask(id)).toMatchObject({
      status: 'ready', current_run_id: outcome === 'open' ? newer : null, consecutive_failures: 1,
    });
  });

  it('keeps the circuit open while a newer failed attempt is still active', async () => {
    const id = await add('a', 'ready', { max_retries: 1 });
    const older = await board.startRun(id);
    const newer = await board.startRun(id);
    await board.recordFailure(id);

    await board.closeRun(older, 'completed');
    expect(await board.getTask(id)).toMatchObject({
      status: 'blocked', current_run_id: newer, consecutive_failures: 1,
    });
    await board.closeRun(newer, 'completed');
    expect(await board.getTask(id)).toMatchObject({
      status: 'ready', current_run_id: null, consecutive_failures: 0,
    });
  });

  it.each([
    ['the older one completes first', ['older', 'newer'], 1],
    ['the newer one fails first', ['newer', 'older'], 1],
  ] as const)('ends the block that two attempts made: %s', async (_, order, left) => {
    const id = await add('a', 'ready', { max_retries: 2 });
    const runs = { older: await board.startRun(id), newer: 0 };
    await board.recordFailure(id);
    runs.newer = await board.startRun(id);
    expect(await board.recordFailure(id)).toBe(true);

    for (const one of order) await board.closeRun(runs[one], one === 'older' ? 'completed' : 'failed');
    expect(await board.getTask(id)).toMatchObject({ status: 'ready', consecutive_failures: left });
    expect(await board.claimTask(id, 'w')).toBe(true);
  });

  it('ends the block of an older attempt when the newer one is over', async () => {
    const id = await add('a', 'ready', { max_retries: 1 });
    const older = await board.startRun(id);
    await board.recordFailure(id);
    const newer = await board.startRun(id);
    await board.closeRun(older, 'completed');
    expect(await board.getTask(id)).toMatchObject({ status: 'blocked', consecutive_failures: 0 });
    await board.closeRun(newer, 'completed');
    expect(await board.getTask(id)).toMatchObject({ status: 'ready' });
  });

  it('counts failures after the latest success when an older attempt completes late', async () => {
    const id = await add('a', 'ready');
    const older = await board.startRun(id);
    const completed = await board.startRun(id);
    await board.closeRun(completed, 'completed');
    await board.recordFailure(id);

    await board.closeRun(older, 'completed');
    expect(await board.getTask(id)).toMatchObject({ consecutive_failures: 1 });
  });

  it('unblocks a circuit break when the same attempt succeeds', async () => {
    const id = await add('a', 'ready', { max_retries: 1 });
    const run = await board.startRun(id);
    await board.recordFailure(id);
    await board.closeRun(run, 'completed');

    expect(await board.getTask(id)).toMatchObject({ status: 'ready', consecutive_failures: 0 });
    expect((await board.listEvents()).filter(({ event_type }) => event_type === 'moved')).toMatchObject([
      { data: { old_status: 'blocked', new_status: 'ready', reason: 'stale_circuit_break_reconciled' } },
    ]);
  });

  it.each(['manual', 'dependency'] as const)('does not unblock a task with a %s block', async (kind) => {
    const id = await add('a', 'ready', { max_retries: 1 });
    const run = await board.startRun(id);
    if (kind === 'manual') await board.moveTask(id, 'blocked');
    await board.recordFailure(id);
    if (kind === 'dependency') await board.linkTasks(await add('unfinished parent'), id);

    await board.closeRun(run, 'completed');
    expect(await board.getTask(id)).toMatchObject({ status: 'blocked', consecutive_failures: 0 });
  });

  it('use the limit of the task, and leave one that is finished', async () => {
    const [strict, finished] = [await add('a', 'running', { max_retries: 1 }), await add('b', 'done')];
    expect([await board.recordFailure(strict), await board.recordFailure(finished)]).toEqual([true, false]);
    expect(await board.getTask(finished)).toMatchObject({ status: 'done', consecutive_failures: 0 });
  });
});

(hasPython ? it : it.skip)('Python and JavaScript go on with each other\'s links, runs, failures and comments', async () => {
  const [parent, child] = [await add('parent', 'ready'), await add('child')];
  await board.linkTasks(parent, child);
  await board.addComment(parent, 'from JavaScript');
  const open = await board.startRun(parent, 'js');
  await board.recordFailure(parent);
  const seen = inPython(file, `
comments = [comment.text for comment in board.get_comments("${parent}")]
board.add_comment("${parent}", "py", "from Python")
run = board.close_run(${open}, "completed", summary="by Python").to_dict()
board.record_failure("${child}")
other = board.start_run("${child}", "py")
board.move_task("${parent}", "done")
result = [comments, run["profile"], board.get_task("${child}").status, other]`);
  expect(seen).toEqual([['from JavaScript'], 'js', 'ready', expect.any(Number)]);
  expect((await board.getComments(parent)).map(({ author, text }) => [author, text])).toEqual([['agent', 'from JavaScript'], ['py', 'from Python']]);
  expect(await board.getRuns(parent)).toMatchObject([{ outcome: 'completed', summary: 'by Python' }]);
  expect(await board.getTask(parent)).toMatchObject({ consecutive_failures: 0, current_run_id: null });
  expect(await board.closeRun(seen[3], 'failed')).toMatchObject({ profile: 'py', outcome: 'failed' });
  expect(await board.getTask(child)).toMatchObject({ consecutive_failures: 1 });
});

(hasPython ? it : it.skip)('reconciles Python failure events and writes the same circuit-break event history', async () => {
  const id = await add('a', 'ready', { max_retries: 1 });
  const older = await board.startRun(id);
  const newer = inPython(file, `
run = board.start_run("${id}", "py")
board.record_failure("${id}", run_id=run)
result = run`);

  await board.closeRun(older, 'completed');
  expect(await board.getTask(id)).toMatchObject({
    status: 'blocked', current_run_id: newer, consecutive_failures: 1,
  });
  await board.closeRun(newer, 'completed');
  const task = inPython(file, `result = board.get_task("${id}").to_dict()`);
  expect(task).toMatchObject({ status: 'ready', current_run_id: null, consecutive_failures: 0 });
});

import { mkdtempSync, readFileSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join, resolve } from 'path';
import { Agent } from '../../../src/agent/simple';
import { ApprovalManager } from '../../../src/ai/tool-approval';
import { openWithAnyDriver } from '../../../src/db/sqlite-driver';
import { getKanbanTools, SQLiteKanbanStore } from '../../../src/kanban';
import type { RecordedRequest } from '../../../src/model-harness/scripted';
import { expectToolCalled, mockModel, toolCall } from '../../../src/testing';
import type { FunctionTool, ToolContext } from '../../../src/tools/decorator';
import { runCli } from '../../helpers/run-cli';
import { hasPython } from './python';

const env = { ...process.env };
let dir: string;
let board: SQLiteKanbanStore;
let tools: Record<string, FunctionTool>;
/** The call as an agent makes it that was allowed to. */
const call = (name: string, args: object = {}, context: ToolContext & { idempotencyKey?: string } = {}) => tools[name].executeRaw(args, { approved: true, ...context });

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'praison-kanban-'));
  process.env.PRAISONAI_KANBAN_DB = join(dir, 'kanban.db');
  delete process.env.PRAISONAI_KANBAN_WORKER;
  board = new SQLiteKanbanStore();
  tools = Object.fromEntries(getKanbanTools({ store: board }).map((tool) => [tool.name, tool]));
});
afterEach(async () => {
  await board.close();
  process.env = { ...env };
  rmSync(dir, { recursive: true, force: true });
});

const yes = () => {
  const manager = new ApprovalManager();
  manager.onApprovalRequest(async () => true);
  return manager;
};
/** What the last tool calls of a request gave, by their order. */
const results = ({ toolResults }: RecordedRequest) => toolResults.map(({ content }) => JSON.parse(content!));

it('one agent plans, two work, and a link holds the order', async () => {
  const planner = mockModel([
    [toolCall('kanban_create', { title: 'Build', status: 'ready' }), toolCall('kanban_create', { title: 'Test' })],
    (request) => {
      const [build, test] = results(request);
      return toolCall('kanban_link', { parent_id: build.id, child_id: test.id });
    },
    'Planned.',
  ]);
  expect(await new Agent({ instructions: 'Plan.', llm: planner, tools: getKanbanTools(), approval: yes() }).run('Release')).toBe('Planned.');

  const work = async (name: string) => {
    const model = mockModel([
      toolCall('kanban_list', { status: 'ready' }),
      (request) => {
        const [{ tasks }] = results(request);
        return tasks.length === 0 ? 'Nothing to do.' : toolCall('kanban_complete', { task_id: tasks[0].id, summary: `by ${name}` });
      },
      (request) => results(request).at(-1).task.title,
    ]);
    const answer = await new Agent({ instructions: 'Work.', llm: model, tools: getKanbanTools() }).run('Go');
    expectToolCalled(model, 'kanban_list');
    return answer;
  };
  expect([await work('one'), await work('two'), await work('three')]).toEqual(['Build', 'Test', 'Nothing to do.']);
  const [first] = await board.listTasks();
  expect(await board.getRuns(first.id)).toMatchObject([{ outcome: 'completed', summary: 'by one' }]);
  expect(await board.getComments(first.id)).toMatchObject([{ author: 'agent', text: 'Completed: by one' }]);
});

it('an agent has to be allowed to create and link tasks, as in Python', () => {
  expect(getKanbanTools().filter(({ approval }) => approval).map(({ name, approval }) => [name, approval]))
    .toEqual([['kanban_create', 'medium'], ['kanban_link', 'medium']]);
});

it('a repeated call of a durable run makes one task', async () => {
  const context = { idempotencyKey: 'run-1:0:kanban_create' };
  const task: any = await call('kanban_create', { title: 'a' }, context);
  expect(await call('kanban_create', { title: 'a' }, { ...context, resumed: true })).toEqual(task);
  expect(await call('kanban_create', { title: 'a' }, { resumed: true })).toEqual({ error: expect.stringContaining('look with kanban_list') });
  expect(await board.listTasks()).toHaveLength(1);
  expect(Object.values(tools).filter(({ isRestartSafe }) => !isRestartSafe).map(({ name }) => name)).toEqual(['kanban_complete', 'kanban_block', 'kanban_comment']);
});

it('kanban_complete closes the attempt that is open, and reports an unknown task', async () => {
  const { id } = await board.createTask({ title: 'a', status: 'ready' });
  await board.claimTask(id, 'w1');
  const run = await board.startRun(id, 'w1');
  expect(await call('kanban_complete', { task_id: id, summary: 'ok', metadata: { tests_run: 3 }, comment: 'fine' })).toMatchObject({
    status: 'done', completed: true, task: { id, status: 'done', claim_lock: null }, run: { id: run, profile: 'w1', outcome: 'completed', metadata: { tests_run: 3 } },
  });
  expect((await board.getComments(id)).map(({ text }) => text)).toEqual(['Completed: fine']);
  expect(await call('kanban_complete', { task_id: 'x' })).toEqual({ error: 'Task x not found; create it before completing it' });
  expect(await call('kanban_runs', { task_id: id })).toMatchObject({ task_id: id, count: 1, runs: [{ outcome: 'completed' }] });
});

it('keeps the parent and its child unchanged if completion cannot save the handoff', async () => {
  const parent = await board.createTask({ title: 'parent', status: 'ready' });
  const child = await board.createTask({ title: 'child' });
  await board.linkTasks(parent.id, child.id);
  await board.claimTask(parent.id, 'w1');
  const run = await board.startRun(parent.id, 'w1');
  const observer = new SQLiteKanbanStore({ path: board.path });
  const { connection } = await openWithAnyDriver(board.path);
  try {
    connection.exec(`CREATE TRIGGER reject_handoff BEFORE UPDATE OF outcome ON task_runs
      BEGIN SELECT RAISE(ABORT, 'test handoff write failure'); END;`);
    expect(await call('kanban_complete', { task_id: parent.id, summary: 'handoff' }))
      .toEqual({ error: expect.stringContaining('test handoff write failure') });
    expect(await observer.getTask(parent.id)).toMatchObject({ status: 'running', claim_lock: 'w1', current_run_id: run });
    expect(await observer.getTask(child.id)).toMatchObject({ status: 'todo' });
    expect(await observer.getRuns(parent.id)).toMatchObject([{ id: run, outcome: null, ended_at: null }]);

    connection.exec('DROP TRIGGER reject_handoff');
    expect(await call('kanban_complete', { task_id: parent.id, summary: 'handoff' })).toMatchObject({
      task: { status: 'done', current_run_id: null },
      run: { id: run, outcome: 'completed', summary: 'handoff' },
    });
    expect(await observer.getTask(child.id)).toMatchObject({ status: 'ready' });
    expect(await observer.getRuns(parent.id)).toMatchObject([{ id: run, outcome: 'completed', summary: 'handoff' }]);
  } finally {
    connection.close();
    await observer.close();
  }
});

it('the other tools do what they say', async () => {
  const task: any = await call('kanban_create', { title: 'a', status: 'ready', priority: 2, assignee: null, max_retries: null });
  await call('kanban_create', { title: 'b', board: 'team' });
  expect(await call('kanban_list')).toMatchObject({ count: 1, limited: false, filters: { board: 'default' }, tasks: [task] });
  expect(await call('kanban_list', { board: 'team', limit: 0 })).toEqual({ count: 0, limited: true, filters: { board: 'team' }, tasks: [] });
  expect(await call('kanban_list', { status: 'soon' })).toEqual({ error: expect.stringContaining('Unknown status "soon"') });

  expect(await call('kanban_heartbeat', { task_id: task.id })).toMatchObject({ heartbeat: true, recorded: false, status: 'working' });
  await board.claimTask(task.id, 'w1');
  expect(await call('kanban_heartbeat', { task_id: task.id, status: 'testing' })).toMatchObject({ recorded: true });
  process.env.PRAISONAI_KANBAN_WORKER = 'w2';
  expect(await call('kanban_heartbeat', { task_id: task.id })).toMatchObject({ recorded: false });
  delete process.env.PRAISONAI_KANBAN_WORKER;
  expect(await call('kanban_block', { task_id: task.id, reason: 'no key' })).toMatchObject({ status: 'blocked', reason: 'no key', task: { status: 'blocked' } });
  expect(await call('kanban_comment', { task_id: task.id, text: 'hi' })).toMatchObject({ task_id: task.id, comment: { author: 'agent', text: 'hi' } });
  const shown: any = await call('kanban_show', { task_id: task.id });
  expect(shown).toMatchObject({ task: { id: task.id }, comment_count: 5 });
  expect(shown.comments[1].text).toMatch(/^Heartbeat: testing at \d\d:\d\d:\d\d$/);
  expect(await call('kanban_show', { task_id: 'x' })).toEqual({ error: 'Task x not found' });
});

it('a worker does not finish or block a task that went to another one', async () => {
  const { id } = await board.createTask({ title: 'a', status: 'ready' });
  await board.claimTask(id, 'w2');
  const run = await board.startRun(id);
  process.env.PRAISONAI_KANBAN_WORKER = 'w1';
  const refused = { error: `Task ${id} is no longer with worker w1` };
  expect(await call('kanban_complete', { task_id: id, summary: 'late' })).toEqual(refused);
  expect(await call('kanban_block', { task_id: id, reason: 'late' })).toEqual(refused);
  expect(await board.getTask(id)).toMatchObject({ status: 'running', claim_lock: 'w2', current_run_id: run });
  process.env.PRAISONAI_KANBAN_WORKER = 'w2';
  expect(await call('kanban_complete', { task_id: id })).toMatchObject({ completed: true });
  // A task that no worker has can be finished by all.
  const free = await board.createTask({ title: 'b' });
  expect(await call('kanban_complete', { task_id: free.id })).toMatchObject({ completed: true });
});

it('null counts as left out', async () => {
  const { id } = await board.createTask({ title: 'a' });
  expect(await call('kanban_list', { status: null, assignee: null, board: null, limit: null })).toMatchObject({ count: 1 });
  expect(await call('kanban_heartbeat', { task_id: id, status: null })).toMatchObject({ status: 'working' });
  expect(await call('kanban_complete', { task_id: id, summary: null, metadata: null, comment: null })).toMatchObject({ completed: true });
});

it('tasks go to the board that the tools were made for', async () => {
  const [create] = getKanbanTools({ store: board, board: 'team' });
  expect(await create.executeRaw({ title: 'a' }, { approved: true })).toMatchObject({ board: 'team' });
  expect(await create.executeRaw({ title: 'a', board: 'other' }, { approved: true })).toMatchObject({ board: 'other' });
});

(hasPython ? it : it.skip)('the model reads the same texts as in Python', () => {
  const source = readFileSync(resolve(__dirname, '../../../../praisonai/praisonai/tools/kanban_tools.py'), 'utf8').replace(/\s+/g, ' ');
  for (const { name, description, parameters } of Object.values(tools)) {
    const [definition] = source.slice(source.indexOf(`def ${name}(`)).split(' try: ');
    expect(definition).toContain(`""" ${description} `);
    for (const [argument, { description: text }] of Object.entries(parameters.properties)) {
      expect(definition).toContain(`${argument}: ${text}`.replace(/\.$/, ''));
    }
  }
});

describe('praisonai-ts kanban', () => {
  const json = async (...args: string[]) => (await runCli('kanban', ...args, '--json')).json;

  it('creates, lists, moves, completes and shows tasks', async () => {
    const { success, id } = await json('create', 'Write', 'it', '--priority', '2', '--status', 'ready');
    expect(success).toBe(true);
    await json('create', 'Other', '--board', 'team', '-a', 'ann');
    expect(await json('list')).toMatchObject({ count: 1, limited: false, tasks: [{ id, title: 'Write it', priority: 2 }] });
    expect(await json('list', '--board', 'team')).toMatchObject({ tasks: [{ title: 'Other', assignee: 'ann' }] });
    expect((await runCli('kanban', 'list')).out).toBe(`${id}  ready       2  Write it\n`);
    expect(await json('create', 'Later', '--priority', '-1')).toMatchObject({ priority: -1 });
    expect((await runCli('kanban', 'move', id, 'running')).out).toBe(`✓ Moved task ${id} to running\n`);
    expect(await json('complete', id, '--summary', 'written')).toMatchObject({ id, status: 'done', run: { outcome: 'completed' } });
    expect(await json('show', id)).toMatchObject({ task: { id }, comments: [{ author: 'cli', text: 'Completed: written' }], runs: [{ summary: 'written' }] });
    expect((await runCli('kanban', 'show', id)).out).toContain('Attempts:\n  completed written\n');
  });

  it.each([
    [['show'], 'Task ID is required: kanban show <id>'],
    [['complete', 'x'], 'Task x not found'],
    [['create'], 'A task needs a title'],
    [['create', 'a', '--status', 'soon'], 'Unknown status "soon"'],
    [['list', '--limit', 'all'], '--limit needs a whole number'],
  ])('%j ends with an error', async (args, message) => {
    expect(await runCli('kanban', ...args)).toMatchObject({ code: 1, out: '', err: expect.stringContaining(message) });
  });

  it('does not find a task on another board', async () => {
    const { id } = await json('create', 'a');
    expect((await runCli('kanban', 'move', id, 'done', '--board', 'team')).err).toBe(`Error: Task ${id} not found on board team\n`);
  });
});

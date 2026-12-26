import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'fs';
import { homedir, tmpdir } from 'os';
import { join } from 'path';
import { openWithAnyDriver } from '../../../src/db/sqlite-driver';
import { getKanbanDbPath, SQLiteKanbanStore, VALID_KANBAN_STATUSES } from '../../../src/kanban';
import { hasPython, inPython } from './python';

jest.mock('os', () => ({ ...jest.requireActual<object>('os'), homedir: jest.fn() }));

let dir: string;
let file: string;
let board: SQLiteKanbanStore;
const env = { ...process.env };
const types = async (store = board) => (await store.listEvents()).map(({ event_type }) => event_type).reverse();

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'praison-kanban-'));
  file = join(dir, 'kanban.db');
  jest.mocked(homedir).mockReturnValue(dir);
  delete process.env.PRAISONAI_KANBAN_DB;
  delete process.env.PRAISONAI_KANBAN_BOARD;
  board = new SQLiteKanbanStore({ path: file });
});
afterEach(async () => {
  await board.close();
  process.env = { ...env };
  rmSync(dir, { recursive: true, force: true });
});

describe('tasks', () => {
  it('are made with the defaults of Python, and found again by another store', async () => {
    const task = await board.createTask({ title: 'Write' });
    expect(task.id).toMatch(/^task_[0-9a-f]{12}$/);
    expect(task.created_at).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00$/);
    expect(task).toEqual({
      id: task.id, title: 'Write', body: '', status: 'todo', assignee: '', priority: 0, tenant: 'default', board: 'default',
      workspace_kind: 'default', branch: null, worktree_path: null, claim_lock: null, claim_expires: null, worker_pid: null,
      last_heartbeat_at: null, metadata: {}, max_retries: null, consecutive_failures: 0, current_run_id: null,
      created_at: task.created_at, updated_at: task.created_at,
    });
    const other = new SQLiteKanbanStore({ path: file });
    expect(await other.getTask(task.id)).toEqual(task);
    expect(await other.getTask('task_none')).toBeUndefined();
    await other.close();
  });

  it('with a known idempotency key are not made again, also when two ask at once', async () => {
    const options = { idempotencyKey: 'order-1' };
    const other = new SQLiteKanbanStore({ path: file });
    const [one, two] = await Promise.all([board.createTask({ title: 'a' }, options), other.createTask({ title: 'b' }, options)]);
    expect(two).toEqual(one);
    expect(await board.listTasks()).toHaveLength(1);
    expect((await other.createTask({ title: 'c', tenant: 'other' }, options)).id).not.toBe(one.id);
    await other.close();
  });

  it('are listed by priority, then by age, and filtered', async () => {
    const add = (title: string, more = {}) => board.createTask({ title, ...more });
    await add('old', { assignee: 'ann' });
    await add('new', { status: 'ready' });
    await add('urgent', { status: 'ready', priority: 5, board: 'team' });
    const titles = async (filter = {}) => (await board.listTasks(filter)).map(({ title }) => title);
    expect(await titles()).toEqual(['urgent', 'old', 'new']);
    expect(await titles({ status: 'ready' })).toEqual(['urgent', 'new']);
    expect(await titles({ status: ['todo', 'done'] })).toEqual(['old']);
    expect(await titles({ assignee: 'ann' })).toEqual(['old']);
    expect(await titles({ board: 'team', claimable: true })).toEqual(['urgent']);
  });

  it('are changed field by field', async () => {
    const { id } = await board.createTask({ title: 'a', metadata: { keep: 1 } });
    const changed = await board.updateTask(id, { title: 'b', priority: 2, metadata: { files: ['x'] }, assignee: undefined });
    expect(changed).toMatchObject({ title: 'b', priority: 2, metadata: { files: ['x'] }, assignee: '', status: 'todo' });
    expect((await board.updateTask(id, { status: 'review', body: 'text' }))).toMatchObject({ status: 'review', body: 'text' });
    expect(await types()).toEqual(['created', 'updated', 'updated', 'moved']);
  });

  it('refuse what does not fit, and stay as they were', async () => {
    const { id } = await board.createTask({ title: 'a' });
    await expect(board.createTask({ title: ' ' })).rejects.toThrow('A task needs a title');
    await expect(board.createTask({ title: 'a', status: 'soon' as never })).rejects.toThrow('Unknown status "soon". Use one of: triage, todo');
    await expect(board.createTask({ title: 'a', priority: 'high' as never })).rejects.toThrow('priority has to be a whole number, not "high"');
    await expect(board.createTask({ title: 'a', max_retries: 0 })).rejects.toThrow('max_retries has to be a whole number from 1');
    await expect(board.updateTask(id, { created_at: 'x' } as never)).rejects.toThrow('created_at of a task cannot be changed');
    await expect(board.updateTask(id, { title: 'b', status: 'soon' as never })).rejects.toThrow('Unknown status');
    await expect(board.moveTask('task_none', 'done')).rejects.toThrow('Task task_none not found');
    expect(await board.listTasks()).toMatchObject([{ id, title: 'a' }]);
  });

  it('are deleted once', async () => {
    const { id } = await board.createTask({ title: 'a' });
    expect([await board.deleteTask(id), await board.deleteTask(id)]).toEqual([true, false]);
    expect(await types()).toEqual(['created', 'deleted']);
  });
});

it('a board has a column for every status, and archived tasks only when asked', async () => {
  const { id } = await board.createTask({ title: 'a', status: 'ready' });
  await board.createTask({ title: 'old', status: 'archived' });
  const { columns, ...rest } = await board.getBoard();
  expect(rest).toEqual({ board: 'default', task_count: 1 });
  expect(Object.keys(columns)).toEqual(expect.arrayContaining([...VALID_KANBAN_STATUSES]));
  expect(columns.ready).toMatchObject([{ id }]);
  expect(columns.archived).toEqual([]);
  expect((await board.getBoard({ includeArchived: true })).columns.archived).toHaveLength(1);
  expect((await board.getBoard({ board: 'other' })).task_count).toBe(0);
});

it('events are found by time and by board, also those of a deleted task', async () => {
  const { id } = await board.createTask({ title: 'a', board: 'team' });
  await board.createTask({ title: 'b' });
  await board.deleteTask(id);
  const now = Date.now() / 1000;
  expect((await board.listEvents({ board: 'team', since: now - 60 })).map(({ event_type }) => event_type)).toEqual(['deleted', 'created']);
  expect(await board.listEvents({ since: now + 60 })).toEqual([]);
  expect((await board.listEvents())[0]).toMatchObject({ task_id: id, data: { task_id: id } });
  expect(Date.parse((await board.listEvents())[0].created_at) / 1000).toBeLessThanOrEqual(now + 1);
});

describe('the file', () => {
  it('is where Python has it', () => {
    const home = join(dir, '.praisonai');
    expect(getKanbanDbPath()).toBe(join(home, 'kanban.db'));
    expect(getKanbanDbPath('team')).toBe(join(home, 'kanban', 'boards', 'team', 'kanban.db'));
    mkdirSync(home);
    writeFileSync(join(home, 'kanban_config.json'), '{"active_board": "chosen"}');
    expect(getKanbanDbPath()).toBe(join(home, 'kanban', 'boards', 'chosen', 'kanban.db'));
    process.env.PRAISONAI_KANBAN_BOARD = 'named';
    expect(getKanbanDbPath()).toBe(join(home, 'kanban', 'boards', 'named', 'kanban.db'));
    expect(() => getKanbanDbPath('../x')).toThrow('cannot be the name of a board');
    process.env.PRAISONAI_KANBAN_DB = file;
    expect(getKanbanDbPath('team')).toBe(file);
  });

  it('is made with its folder at the first use, and tasks go to the board of the store', async () => {
    const team = new SQLiteKanbanStore({ board: 'team' });
    expect(existsSync(team.path)).toBe(false);
    expect(await team.createTask({ title: 'a' })).toMatchObject({ board: 'team' });
    expect((await team.getBoard()).task_count).toBe(1);
    await team.close();
    expect(await team.listTasks()).toHaveLength(1); // opened again
    await team.close();
  });

  it('that cannot be a board is named in the error, and may be repaired', async () => {
    writeFileSync(file, 'this is a text and no database at all'.repeat(100));
    await expect(board.listTasks()).rejects.toThrow(file);
    rmSync(file);
    expect(await board.listTasks()).toEqual([]);
  });

  it('is waited for while another process writes, without stopping this one', async () => {
    await board.listTasks();
    const { connection } = await openWithAnyDriver(file);
    connection.exec('BEGIN IMMEDIATE');
    const created = board.createTask({ title: 'a' });
    let refused = 0;
    while (refused === 0) refused += await Promise.race([created.then(() => { throw new Error('written too early'); }), new Promise<number>((resolve) => setTimeout(() => resolve(1), 1))]);
    connection.exec('COMMIT');
    connection.close();
    expect(await created).toMatchObject({ title: 'a' });
  });

  it('of an older version gets the columns that are new', async () => {
    const { connection } = await openWithAnyDriver(file);
    connection.exec(`CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT, status TEXT, assignee TEXT, priority INTEGER, tenant TEXT,
      board TEXT, claim_lock TEXT, metadata TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      version INTEGER DEFAULT 1, idempotency_key TEXT);
      CREATE UNIQUE INDEX idx_tasks_idempotency ON tasks(board, idempotency_key);
      INSERT INTO tasks (id, title, status, board, tenant, idempotency_key) VALUES ('task_old', 'a', 'ready', 'default', 'default', 'k');`);
    connection.close();
    const old = await board.getTask('task_old');
    expect(old).toMatchObject({ workspace_kind: 'default', consecutive_failures: 0, metadata: {} });
    expect(old!.created_at).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$/);
    expect(await board.createTask({ title: 'b', tenant: 'other' }, { idempotencyKey: 'k' })).toMatchObject({ title: 'b' });
  });
});

(hasPython ? describe : describe.skip)('with Python', () => {
  const schema = `
with board._get_connection() as conn:
    result = {row["name"]: " ".join(row["sql"].split()).replace("( ", "(").replace(" )", ")") for row in conn.execute("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL")}`;

  it('the tables are the same', async () => {
    await board.listTasks();
    const mine = inPython(file, schema);
    expect(Object.keys(mine)).toHaveLength(16); // with sqlite_sequence
    expect(mine).toEqual(inPython(join(dir, 'python.db'), schema));
  });

  it('each reads what the other wrote', async () => {
    const task = await board.createTask({ title: 'Schön', priority: 3, metadata: { files: ['a'] }, max_retries: 2 }, { idempotencyKey: 'k' });
    const [known, theirs] = inPython(file, `
known = board.create_task({"title": "again"}, idempotency_key="k").to_dict()
other = board.create_task({"title": "Python", "status": "scheduled", "metadata": {"n": 1}}).to_dict()
board.update_task(other["id"], {"body": "text"})
result = [known, other]`);
    expect(known).toEqual({ ...task, metadata: '{"files": ["a"]}' });
    expect(await board.getTask(theirs.id)).toMatchObject({ title: 'Python', body: 'text', metadata: { n: 1 }, created_at: theirs.created_at });
    expect((await board.getBoard()).columns.scheduled).toMatchObject([{ id: theirs.id }]);
    expect(inPython(file, 'result = [event.event_type for event in board.list_events()]').sort()).toEqual(['created', 'created', 'updated']);
    expect(await types()).toEqual(['created', 'created', 'updated']);
  });
});

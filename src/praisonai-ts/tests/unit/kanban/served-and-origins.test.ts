import { AsyncLocalStorage } from 'async_hooks';
import { mkdtempSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { Agent } from '../../../src/agent';
import { createPagesHandler, createRouteHandler } from '../../../src/ai/nextjs';
import { createHonoHandler } from '../../../src/ai/server';
import { openTurns, type TurnApproval } from '../../../src/ai/tool-approval';
import { startWebhookServer } from '../../../src/bots/http';
import { openWithAnyDriver } from '../../../src/db/sqlite-driver';
import { getKanbanTools, SQLiteKanbanStore } from '../../../src/kanban';
import { MCPServer } from '../../../src/mcp/server';
import { AgentSessions } from '../../../src/os/agent-sessions';
import { AgentOS } from '../../../src/os/agentos';
import { A2A } from '../../../src/ui/a2a';
import { servesOthers } from '../../../src/utils/serves-others';
import { hasPython, inPython } from './python';

let dir: string;
let file: string;
let board: SQLiteKanbanStore;
const savedEnv = { ...process.env };

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'praison-kanban-served-'));
  file = join(dir, 'kanban.db');
  delete process.env.PRAISONAI_KANBAN_DB;
  delete process.env.PRAISONAI_KANBAN_BOARD;
  delete process.env.PRAISONAI_KANBAN_SERVED;
  board = new SQLiteKanbanStore({ path: file });
});

afterEach(async () => {
  await board.close();
  process.env = { ...savedEnv };
  rmSync(dir, { recursive: true, force: true });
});

async function rawRows(sql: string, ...params: string[]): Promise<any[]> {
  const { connection } = await openWithAnyDriver(file);
  try {
    return connection.prepare(sql).all(...params);
  } finally {
    connection.close();
  }
}

describe('task_served and task_origins', () => {
  it('leaves local tasks unmarked by default', async () => {
    const task = await board.createTask({ title: 'Local task', status: 'ready' });
    expect(await board.madeForOthers(task.id)).toBe(false);
    expect(await board.getOrigin(task.id)).toBeUndefined();
    expect(await rawRows('SELECT task_id FROM task_served WHERE task_id = ?', task.id)).toEqual([]);
    expect(await rawRows('SELECT task_id FROM task_origins WHERE task_id = ?', task.id)).toEqual([]);
  });

  it('records task_served from per-call and store-level options', async () => {
    const perCall = await board.createTask({ title: 'Remote call', status: 'ready' }, { served: true });
    expect(await board.madeForOthers(perCall.id)).toBe(true);
    expect(await rawRows('SELECT task_id FROM task_served WHERE task_id = ?', perCall.id)).toEqual([{ task_id: perCall.id }]);

    const servedStore = new SQLiteKanbanStore({ path: file, served: true });
    try {
      const fromStore = await servedStore.createTask({ title: 'From served store', status: 'ready' });
      const overridden = await servedStore.createTask({ title: 'Explicit local', status: 'ready' }, { served: false });
      expect(await board.madeForOthers(fromStore.id)).toBe(true);
      expect(await board.madeForOthers(overridden.id)).toBe(false);
    } finally {
      await servedStore.close();
    }
  });

  it('records task_origins matching Python JSON columns and keeps origin out of tasks and events', async () => {
    const task = await board.createTask({ title: 'From telegram', status: 'ready' }, {
      origin: {
        channel: 'telegram',
        channel_id: 'chat-4711',
        thread_id: '7',
        account: 'work',
        user_id: '5',
        user_name: 'ann',
      },
    });
    expect(await board.madeForOthers(task.id)).toBe(true);
    expect(await board.getOrigin(task.id)).toEqual({
      channel: 'telegram',
      channel_id: 'chat-4711',
      thread_id: '7',
      account: 'work',
      user_id: '5',
      user_name: 'ann',
    });

    const rows = await rawRows('SELECT task_id, origin, notified FROM task_origins WHERE task_id = ?', task.id);
    expect(rows).toEqual([{
      task_id: task.id,
      origin: JSON.stringify({
        channel: 'telegram',
        channel_id: 'chat-4711',
        thread_id: '7',
        account: 'work',
        user_id: '5',
        user_name: 'ann',
      }),
      notified: null,
    }]);

    // Chat IDs stay out of tasks and task_events.
    expect(JSON.stringify(task)).not.toContain('chat-4711');
    const events = await board.listEvents();
    expect(JSON.stringify(events)).not.toContain('chat-4711');
  });

  it('normalizes omitted optional origin fields to null and skips incomplete origins on create', async () => {
    const minimal = await board.createTask({ title: 'Minimal origin' }, {
      origin: { channel: 'slack', channel_id: 'C123' },
    });
    expect(await board.getOrigin(minimal.id)).toEqual({
      channel: 'slack',
      channel_id: 'C123',
      thread_id: null,
      account: null,
      user_id: null,
      user_name: null,
    });

    const emptyChannel = await board.createTask({ title: 'No channel' }, {
      origin: { channel: '', channel_id: 'C123' },
    });
    const emptyChat = await board.createTask({ title: 'No chat' }, {
      origin: { channel: 'slack', channel_id: '   ' },
    });
    expect(await board.madeForOthers(emptyChannel.id)).toBe(false);
    expect(await board.madeForOthers(emptyChat.id)).toBe(false);
  });

  it('exposes markServed and setOrigin helpers with task validation', async () => {
    const task = await board.createTask({ title: 'Existing' });
    expect(await board.madeForOthers(task.id)).toBe(false);

    await board.markServed(task.id);
    expect(await board.madeForOthers(task.id)).toBe(true);

    await board.setOrigin(task.id, { channel: 'discord', channel_id: '999', user_name: 'sam' });
    expect(await board.getOrigin(task.id)).toEqual({
      channel: 'discord',
      channel_id: '999',
      thread_id: null,
      account: null,
      user_id: null,
      user_name: 'sam',
    });

    await expect(board.markServed('task_missing')).rejects.toThrow('Task task_missing not found');
    await expect(board.setOrigin('task_missing', { channel: 'discord', channel_id: '1' })).rejects.toThrow('Task task_missing not found');
    await expect(board.setOrigin(task.id, { channel: '', channel_id: '1' })).rejects.toThrow('Origin requires non-empty channel and channel_id');
  });

  it('auto-marks tasks as served from PRAISONAI_KANBAN_SERVED and active bot turns', async () => {
    process.env.PRAISONAI_KANBAN_SERVED = '1';
    const fromEnv = await board.createTask({ title: 'Child of served worker' });
    expect(await board.madeForOthers(fromEnv.id)).toBe(true);

    delete process.env.PRAISONAI_KANBAN_SERVED;
    const fromTurn = await openTurns(() => new AsyncLocalStorage<TurnApproval>()).run(
      { isDefault: true },
      () => board.createTask({ title: 'Created during bot turn' }),
    );
    expect(await board.madeForOthers(fromTurn.id)).toBe(true);

    const afterTurn = await board.createTask({ title: 'Outside bot turn' });
    expect(await board.madeForOthers(afterTurn.id)).toBe(false);
  });

  it('preserves first origin on idempotent create and removes markers on delete', async () => {
    const first = await board.createTask(
      { title: 'Idempotent' },
      { idempotencyKey: 'key-1', origin: { channel: 'telegram', channel_id: '100' } },
    );
    const replay = await board.createTask(
      { title: 'Idempotent replay' },
      { idempotencyKey: 'key-1', origin: { channel: 'telegram', channel_id: '200' }, served: true },
    );
    expect(replay.id).toBe(first.id);
    expect((await board.getOrigin(first.id))?.channel_id).toBe('100');
    expect(await rawRows('SELECT task_id FROM task_served WHERE task_id = ?', first.id)).toEqual([]);

    await board.markServed(first.id);
    expect(await board.deleteTask(first.id)).toBe(true);
    expect(await board.madeForOthers(first.id)).toBe(false);
    expect(await board.getOrigin(first.id)).toBeUndefined();
    expect(await rawRows('SELECT task_id FROM task_served WHERE task_id = ?', first.id)).toEqual([]);
    expect(await rawRows('SELECT task_id FROM task_origins WHERE task_id = ?', first.id)).toEqual([]);
  });

  it('forwards served and origin options through getKanbanTools', async () => {
    const [createTool] = getKanbanTools({
      store: board,
      served: true,
      origin: { channel: 'telegram', channel_id: '555', thread_id: '9' },
    });
    const created: any = await createTool.executeRaw({ title: 'Via tool', status: 'ready' }, { approved: true });
    expect(await board.madeForOthers(created.id)).toBe(true);
    expect(await board.getOrigin(created.id)).toEqual({
      channel: 'telegram',
      channel_id: '555',
      thread_id: '9',
      account: null,
      user_id: null,
      user_name: null,
    });
  });
});

(hasPython ? describe : describe.skip)('task_served and task_origins with Python', () => {
  it('writes rows readable by Python made_for_others and pending_outcomes', async () => {
    const local = await board.createTask({ title: 'Local from TS', status: 'ready' });
    const served = await board.createTask({ title: 'Served from TS', status: 'ready' }, { served: true });
    const fromChat = await board.createTask({ title: 'Chat from TS', status: 'ready' }, {
      origin: { channel: 'telegram', channel_id: '100', thread_id: '7', account: 'work', user_id: '5', user_name: 'ann' },
    });
    await board.completeTask(fromChat.id, { summary: 'All done', author: 'worker' });

    const seen = inPython(file, `
result = {
    "local": board.made_for_others(${JSON.stringify(local.id)}),
    "served": board.made_for_others(${JSON.stringify(served.id)}),
    "chat": board.made_for_others(${JSON.stringify(fromChat.id)}),
    "outcomes": board.pending_outcomes(),
}`);
    expect(seen.local).toBe(false);
    expect(seen.served).toBe(true);
    expect(seen.chat).toBe(true);
    expect(seen.outcomes).toEqual([{
      task_id: fromChat.id,
      title: 'Chat from TS',
      status: 'done',
      key: expect.stringContaining(`kanban:${fromChat.id}:done:`),
      origin: {
        channel: 'telegram',
        channel_id: '100',
        thread_id: '7',
        account: 'work',
        user_id: '5',
        user_name: 'ann',
      },
      detail: 'All done',
    }]);
  });

  it('reads task_served and task_origins written by Python', async () => {
    await board.listTasks();
    const ids = inPython(file, `
import json
t_local = board.create_task({"title": "Python local"})
t_served = board.create_task({"title": "Python served"})
t_origin = board.create_task({"title": "Python origin"})
with board._get_connection() as conn:
    conn.execute("INSERT INTO task_served (task_id) VALUES (?)", (t_served.id,))
    conn.execute(
        "INSERT INTO task_origins (task_id, origin) VALUES (?, ?)",
        (t_origin.id, json.dumps({
            "channel": "slack", "channel_id": "C9", "thread_id": None,
            "account": None, "user_id": "U1", "user_name": "bob",
        })),
    )
result = {"local": t_local.id, "served": t_served.id, "origin": t_origin.id}`);

    expect(await board.madeForOthers(ids.local)).toBe(false);
    expect(await board.madeForOthers(ids.served)).toBe(true);
    expect(await board.madeForOthers(ids.origin)).toBe(true);
    expect(await board.getOrigin(ids.origin)).toEqual({
      channel: 'slack',
      channel_id: 'C9',
      thread_id: null,
      account: null,
      user_id: 'U1',
      user_name: 'bob',
    });
  });
});

/** A lookup that finds nothing answers `undefined` in one SQLite driver and `null` in the other. */
describe.each(['node', 'better-sqlite3'])('with the %s driver', (driver) => {
  it('a local task is not made for others', async () => {
    process.env.PRAISONAI_SQLITE_DRIVER = driver;
    const store = new SQLiteKanbanStore({ path: join(dir, 'driver.db') });
    try {
      const task = await store.createTask({ title: 'Local task' });
      expect(await store.madeForOthers(task.id)).toBe(false);
      expect(await store.madeForOthers('no-such-task')).toBe(false);
      await store.markServed(task.id);
      expect(await store.madeForOthers(task.id)).toBe(true);
    } finally {
      await store.close();
    }
  });
});

// Last: what a server marks holds for the rest of the process.
describe('a process with a server', () => {
  it('records its tasks as made for others, also outside a bot turn', async () => {
    new AgentSessions(1);
    const task = await board.createTask({ title: 'From a server', status: 'ready' });
    expect(await board.madeForOthers(task.id)).toBe(true);
    const local = await board.createTask({ title: 'Explicit local' }, { served: false });
    expect(await board.madeForOthers(local.id)).toBe(false);
  });
});

describe('a server marks the process as serving others', () => {
  const flag = Symbol.for('praisonai.servesOthers');
  const forget = () => { delete (globalThis as { [flag]?: boolean })[flag]; };
  afterEach(forget);

  const starts: Array<[string, () => unknown]> = [
    ['a route handler of your own', () => createRouteHandler({ handler: async () => 'ok' })],
    ['a pages handler', () => createPagesHandler({ handler: async () => 'ok' })],
    ['a server handler', () => createHonoHandler({ handler: async () => 'ok' })],
    ['an endpoint mounted in a server of your own', () => new A2A({ agent: new Agent({ instructions: 'Help.' }) })],
    ['a webhook server', async () => (await startWebhookServer(async () => new Response('ok'), {
      port: 0, host: '127.0.0.1', path: '/hook', name: 'test', secret: 'test-secret',
    })).close()],
    ['an MCP server over HTTP', async () => {
      const server = new MCPServer({ name: 'test' });
      await server.startHttp(0);
      await server.stop();
    }],
    ['an AgentOS app', () => new AgentOS({ agents: [] }).getApp()],
  ];

  it.each(starts)('%s', async (_name, start) => {
    forget();
    expect(servesOthers()).toBe(false);
    await start();
    expect(servesOthers()).toBe(true);
    const task = await board.createTask({ title: 'Asked for over the network' });
    expect(await board.madeForOthers(task.id)).toBe(true);
  });

  it('leaves the process as it was when the route handler cannot be made', () => {
    forget();
    expect(() => createRouteHandler({})).toThrow('needs an `agent` or a `handler`');
    expect(servesOthers()).toBe(false);
  });
});

/** Whose conversation an agent continues when a flow runs several branches or items at once. */
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startTeamModelServer, type TeamModelServer } from '../agent/team-model-server';
import { startModelServer } from '../../helpers/http-model-server';
import { removeFolder } from '../../helpers/remove-folder';
import { Agent, AgentFlow, Include, Loop, Parallel, YAMLWorkflowParser } from '../../../src';
import { MemoryDbAdapter } from '../../../src/db/memory-adapter';
import { SqliteDbAdapter } from '../../../src/db/sqlite-adapter';
import { SessionFileStore } from '../../../src/session/file-store';
import { openConversation } from '../../../src/cli/runtime/conversation';

const items = ['x', 'y', 'z'];
let server: TeamModelServer;
let savedEnv: NodeJS.ProcessEnv;
beforeEach(async () => {
  savedEnv = { ...process.env };
  server = await startTeamModelServer((request) => `re ${request.prompt}`);
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'dummy';
});
afterEach(async () => { process.env = savedEnv; await server.close(); });

const agent = (name: string, more: object = {}) =>
  new Agent({ name, instructions: name, llm: 'gpt-4o-mini', verbose: false, stream: false, ...more });
/** The user turns of every request, in the order they arrived. */
const userTurns = () => server.seen.map((request) =>
  JSON.parse(request.all).filter((m: any) => m.role === 'user').map((m: any) => m.content));

it('an agent that only one branch uses keeps its own conversation', async () => {
  const [a, b] = [agent('A'), agent('B')];
  const flow = new AgentFlow('flow').addStep(new Parallel([a, b]));
  await flow.run('one');
  await flow.run('two');
  expect(userTurns().slice(2)).toEqual([['one', 'two'], ['one', 'two']]);
  await a.chat('three');
  expect(userTurns().pop()).toEqual(['one', 'two', 'three']);
});

it.each([
  ['agents', (a: Agent) => [a, a]],
  ['flow.agent() steps', (a: Agent) => ['p', 'q'].map((name) => new Include(null, new AgentFlow(name).agent(a)))],
])('an agent that two branches use does not read the other branch (%s)', async (_name, branches) => {
  const a = agent('A');
  await a.chat('before');
  // One at a time, so that the second would see all of the first.
  await new AgentFlow('flow').addStep(new Parallel(branches(a), 1)).run('go');
  expect(userTurns().slice(1)).toEqual([['before', 'go'], ['before', 'go']]);
  expect(a.getHistory()).toHaveLength(2);
});

it('items stay apart in a flow that a parallel loop includes', async () => {
  const a = agent('A');
  for (const inner of [new AgentFlow({ name: 'steps', steps: [a, a] }), new AgentFlow('calls').agent(a).agent(a)]) {
    server.seen.length = 0;
    await new AgentFlow('flow').addStep(new Loop(new Include(null, inner), { over: 'items', parallel: true, maxWorkers: 1 }))
      .run('go', { variables: { items } });
    expect(userTurns()).toEqual(items.flatMap((item) => [[item], [item, `re ${item}`]]));
  }
});

it('items stay apart in a YAML parallel loop', async () => {
  const flow = new YAMLWorkflowParser().parseString(`
name: digest
agents:
  writer: { name: Writer, role: Writer, llm: gpt-4o-mini }
variables: { items: [x, y, z] }
steps:
  - loop: { over: items, parallel: true, max_workers: 1 }
    agent: writer
    action: "Summarise {{item}}"
`);
  await flow.run('go');
  expect(userTurns()).toEqual(items.map((item) => [`Summarise ${item}`]));
});

it('items that run at once still start from the saved session, and are saved to it', async () => {
  const rows = [{ role: 'user', content: 'my name is Bo' }, { role: 'assistant', content: 'hi Bo' }];
  const db = {
    connect: async () => {}, disconnect: async () => {}, getMessages: async () => [...rows],
    saveMessage: async (row: any) => { rows.push({ role: row.role, content: row.content }); },
  };
  const a = agent('A', { db, sessionId: 's' });
  await new AgentFlow('flow').addStep(new Loop(a, { over: 'items', parallel: true })).run('go', { variables: { items } });
  // They run at once, so their requests may arrive in any order.
  expect(userTurns().sort()).toEqual([...items].sort().map((item) => ['my name is Bo', item]));
  const saved = rows.map((row) => row.content);
  for (const item of items) expect(saved).toEqual(expect.arrayContaining([item, `re ${item}`]));
  expect(rows).toHaveLength(8);
});

it('a cached answer is not used in a branch that said something else before', async () => {
  const a = agent('A', { cache: true });
  const branch = (first: string) => new Include(null, new AgentFlow(first)
    .addStep({ name: 'first', execute: async () => first }).agent(a)
    .addStep({ name: 'second', execute: async () => 'and now?' }).agent(a));
  const run = () => new AgentFlow('flow').addStep(new Parallel([branch('p'), branch('q')], 1)).run('go');
  await run();
  expect(userTurns()).toEqual([['p'], ['p', 'and now?'], ['q'], ['q', 'and now?']]);
  await run();
  expect(server.seen).toHaveLength(4);
});

it('a cached answer is used inside a parallel loop too', async () => {
  const a = agent('A', { cache: true });
  await new AgentFlow('flow').addStep(new Loop(a, { over: 'items', parallel: true, maxWorkers: 1 }))
    .run('go', { variables: { items: ['x', 'x'] } });
  expect(server.seen).toHaveLength(1);
});

describe('restoring an agent chat after parallel branches (JS-16)', () => {
  let folder: string;
  beforeEach(() => { folder = mkdtempSync(join(tmpdir(), 'branch-chat-')); });
  afterEach(() => { removeFolder(folder); });

  it.each([
    ['memory', () => new MemoryDbAdapter()],
    ['SQLite', () => new SqliteDbAdapter(join(folder, 'chat.db'))],
    ['session files', () => new SessionFileStore(join(folder, 'sessions')) as any],
  ])('keeps parallel branch turns saved with a mark, and leaves them out on restart (%s)', async (_name, open) => {
    const db = open();
    try {
      const make = () => agent('A', { db, sessionId: 's' });

      const before = make();
      await before.chat('hello');
      await new AgentFlow('par').addStep(new Parallel([before, before], 1)).run('branch-work');
      await new AgentFlow('loop').addStep(new Loop(before, { over: 'items', parallel: true, maxWorkers: 1 }))
        .run('go', { variables: { items: ['item-1', 'item-2'] } });
      await before.chat('after-branches');

      // Before restart: branch turns are not in the agent's own chat.
      expect(before.getHistory().map((m) => m.content)).toEqual(['hello', 're hello', 'after-branches', 're after-branches']);

      // Stored record keeps all turns, with branch turns clearly marked.
      const rows = await db.getMessages('s');
      const normalRows = rows.filter((r: any) => !r.metadata?.branch);
      const branchRows = rows.filter((r: any) => r.metadata?.branch === true);
      expect(normalRows.map((r: any) => r.content)).toEqual(['hello', 're hello', 'after-branches', 're after-branches']);
      expect(branchRows.map((r: any) => r.content)).toEqual([
        'branch-work', 're branch-work', 'branch-work', 're branch-work',
        'item-1', 're item-1', 'item-2', 're item-2',
      ]);

      // After restart: only the non-branch chat history is restored.
      server.seen.length = 0;
      const after = make();
      await after.chat('next');
      expect(userTurns()).toEqual([['hello', 'after-branches', 'next']]);
      expect(after.getHistory().map((m) => m.content)).toEqual([
        'hello', 're hello', 'after-branches', 're after-branches', 'next', 're next',
      ]);
    } finally {
      if (typeof db.disconnect === 'function') await db.disconnect();
    }
  });

  it('does not let many saved branch rows crowd out normal chat under historyLimit', async () => {
    const db = new MemoryDbAdapter();
    const make = (historyLimit = 4) => agent('A', { db, sessionId: 's', historyLimit });

    const first = make();
    await first.chat('first');
    await first.chat('second');
    await first.chat('third');
    await new AgentFlow('loop').addStep(new Loop(first, { over: 'items', parallel: true, maxWorkers: 1 }))
      .run('go', { variables: { items: ['b1', 'b2', 'b3', 'b4'] } });

    // 6 normal rows + 8 branch rows = 14 rows; historyLimit: 4 should restore the last 4 normal rows.
    server.seen.length = 0;
    const resumed = make(4);
    await resumed.chat('fourth');
    expect(userTurns()).toEqual([['second', 'third', 'fourth']]);
    expect(await db.getMessages('s')).toHaveLength(16);
  });

  it('still restores an agent that only one branch of Parallel used', async () => {
    const db = new MemoryDbAdapter();
    const a = agent('A', { db, sessionId: 's-a' });
    const b = agent('B', { db, sessionId: 's-b' });
    await new AgentFlow('flow').addStep(new Parallel([a, b])).run('solo-branch');

    expect(a.getHistory().map((m) => m.content)).toEqual(['solo-branch', 're solo-branch']);
    expect((await db.getMessages('s-a')).every((r: any) => !r.metadata?.branch)).toBe(true);

    server.seen.length = 0;
    const restarted = agent('A', { db, sessionId: 's-a' });
    await restarted.chat('follow-up');
    expect(userTurns()).toEqual([['solo-branch', 'follow-up']]);
  });

  it('marks and filters tool-call rounds inside a parallel branch', async () => {
    const toolServer = await startModelServer(({ messages }) => {
      const last = messages[messages.length - 1];
      return last.role === 'user' && last.content === 'lookup'
        ? { tools: [{ name: 'look', args: { q: 'x' }, id: `c${messages.length}` }] }
        : { text: `done ${last.content}` };
    });
    try {
      const db = new MemoryDbAdapter();
      const make = () => new Agent({
        name: 'A', instructions: 'Help', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: toolServer.url,
        db, sessionId: 's-tool', verbose: false, stream: false,
        tools: [function look(q: string) { return `found ${q}`; }],
      } as any);
      const first = make();
      await first.chat('hi');
      await new AgentFlow('par').addStep(new Parallel([first, first], 1)).run('lookup');

      const rows = await db.getMessages('s-tool');
      const branchRows = rows.filter((r) => r.metadata?.branch === true);
      expect(branchRows.map((r) => r.role)).toEqual(['user', 'assistant', 'tool', 'assistant', 'user', 'assistant', 'tool', 'assistant']);

      const restarted = make();
      await restarted.chat('again');
      const lastReqRoles = toolServer.requests[toolServer.requests.length - 1].messages.slice(1).map((m) => m.role);
      expect(lastReqRoles).toEqual(['user', 'assistant', 'user']);
      expect(restarted.getHistory().map((m) => m.content)).toEqual(['hi', 'done hi', 'again', 'done again']);
    } finally {
      await toolServer.close();
    }
  });

  it('CLI openConversation leaves out marked branch rows while keeping normal chat', async () => {
    const dbPath = join(folder, 'cli.db');
    const db = new SqliteDbAdapter(dbPath);
    const a = agent('A', { db, sessionId: 'cli-s' });
    await a.chat('hello');
    await new AgentFlow('par').addStep(new Parallel([a, a], 1)).run('branch-only');
    await db.disconnect();

    const conversation = await openConversation({ session: 'cli-s', db: `sqlite:${dbPath}` });
    expect(conversation.history).toEqual([
      { role: 'user', content: 'hello' },
      { role: 'assistant', content: 're hello' },
    ]);
  });

  it('CLI conversation.replace (/undo and /clear) updates active turns while preserving branch audit rows', async () => {
    const dbPath = join(folder, 'cli-undo.db');
    const db = new SqliteDbAdapter(dbPath);
    const a = agent('A', { db, sessionId: 'cli-undo' });
    await a.chat('first');
    await new AgentFlow('par').addStep(new Parallel([a, a], 1)).run('branch-audit');
    await a.chat('second');
    const beforeBranchRows = (await db.getMessages('cli-undo')).filter((r) => r.metadata?.branch);
    expect(beforeBranchRows.map((r) => r.content)).toEqual([
      'branch-audit', 're branch-audit', 'branch-audit', 're branch-audit',
    ]);
    await db.disconnect();

    const conversation = await openConversation({ session: 'cli-undo', db: `sqlite:${dbPath}` });
    expect(conversation.history).toEqual([
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 're first' },
      { role: 'user', content: 'second' },
      { role: 'assistant', content: 're second' },
    ]);

    // Simulate /undo: drop the second turn while keeping the first.
    await conversation.replace(conversation.history.slice(0, 2));

    const reopened = await openConversation({ session: 'cli-undo', db: `sqlite:${dbPath}` });
    expect(reopened.history).toEqual([
      { role: 'user', content: 'first' },
      { role: 'assistant', content: 're first' },
    ]);

    const verifyDb = new SqliteDbAdapter(dbPath);
    try {
      const afterRows = await verifyDb.getMessages('cli-undo');
      const afterNormal = afterRows.filter((r) => !r.metadata?.branch);
      const afterBranch = afterRows.filter((r) => r.metadata?.branch);
      expect(afterNormal.map((r) => ({ role: r.role, content: r.content }))).toEqual([
        { role: 'user', content: 'first' },
        { role: 'assistant', content: 're first' },
      ]);
      expect(afterBranch.map(({ role, content, createdAt, metadata }) => ({ role, content, createdAt, metadata }))).toEqual(
        beforeBranchRows.map(({ role, content, createdAt, metadata }) => ({ role, content, createdAt, metadata })),
      );

      // Simulate /clear: drop all active turns, branch audit rows still remain intact.
      await reopened.replace([]);
      const cleared = await openConversation({ session: 'cli-undo', db: `sqlite:${dbPath}` });
      expect(cleared.history).toEqual([]);
      const clearedBranch = (await verifyDb.getMessages('cli-undo')).filter((r) => r.metadata?.branch);
      expect(clearedBranch.map(({ role, content, createdAt, metadata }) => ({ role, content, createdAt, metadata }))).toEqual(
        beforeBranchRows.map(({ role, content, createdAt, metadata }) => ({ role, content, createdAt, metadata })),
      );
    } finally {
      await verifyDb.disconnect();
    }
  });
});

/**
 * Every way to run an agent keeps the same conversation: chat(), start(),
 * stream() and streamEvents() send the same history and save the same rows
 * (Python: start() and iter_stream() append to chat_history like chat()).
 *
 * Work that is not a conversation (team tasks, scheduled checks, routed
 * requests) must not collect one.
 */
import { startTinyChatServer, talk, type TinyChatServer } from '../../helpers/tiny-chat-server';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { Heartbeat } from '../../../src/agent/heartbeat';
import { Workflow } from '../../../src/workflows';
import { SqliteDbAdapter } from '../../../src/db/sqlite-adapter';

const lastUser = (body: any): string => body.messages.filter((m: any) => m.role === 'user').pop().content;

type Turn = (agent: Agent, prompt: string) => Promise<string>;

const ENTRY_POINTS: Record<string, Turn> = {
  chat: (a, p) => a.chat(p),
  start: (a, p) => a.start(p, undefined, () => undefined),
  stream: async (a, p) => {
    let text = '';
    for await (const token of a.stream(p)) text += token;
    return text;
  },
  streamEvents: async (a, p) => {
    let text = '';
    for await (const event of a.streamEvents(p)) if (event.type === 'finish') text = event.text;
    return text;
  },
};

describe('conversation memory', () => {
  let server: TinyChatServer;
  let write: jest.SpyInstance;

  beforeEach(async () => {
    write = jest.spyOn(process.stdout, 'write').mockImplementation(() => true);
    server = await startTinyChatServer((body) =>
      lastUser(body) === 'failed' ? { status: 400 } : { text: `re ${lastUser(body)}` });
  });
  afterEach(async () => {
    write.mockRestore();
    await server.close();
  });

  const agent = (config: Partial<SimpleAgentConfig> = {}) =>
    new Agent({ name: 'A', instructions: 'sys', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, ...config });

  describe.each(Object.entries(ENTRY_POINTS))('%s()', (_name, turn) => {
    it.each([true, false])('sends and keeps the earlier turns (stream: %s)', async (stream) => {
      const a = agent({ stream });
      expect(await turn(a, 'one')).toBe('re one');
      expect(await turn(a, 'two')).toBe('re two');
      expect(talk(server.requests[1])).toEqual(['user: one', 'assistant: re one', 'user: two']);
      expect(a.getHistory().map((m) => m.content)).toEqual(['one', 're one', 'two', 're two']);
    });

    it('saves the same rows to SQLite and restores them', async () => {
      const db = new SqliteDbAdapter({ filename: ':memory:' });
      const first = agent({ db, sessionId: 's' });
      await turn(first, 'one');
      await turn(first, 'two');
      const rows = await db.getMessages('s');
      expect(rows.map((r) => [r.role, r.content])).toEqual([
        ['user', 'one'], ['assistant', 're one'], ['user', 'two'], ['assistant', 're two'],
      ]);

      await turn(agent({ db, sessionId: 's' }), 'three');
      expect(talk(server.requests[2])).toEqual([
        'user: one', 'assistant: re one', 'user: two', 'assistant: re two', 'user: three',
      ]);
    });
  });

  it('shares one conversation between the entry points', async () => {
    const a = agent();
    for (const [name, turn] of Object.entries(ENTRY_POINTS)) await turn(a, name);
    expect(talk(server.requests[3])).toEqual([
      'user: chat', 'assistant: re chat', 'user: start', 'assistant: re start',
      'user: stream', 'assistant: re stream', 'user: streamEvents',
    ]);
  });

  it('does not keep a turn that failed or that the reader left', async () => {
    const a = agent();
    for await (const _ of a.stream('left')) break;
    await expect(a.start('failed')).rejects.toThrow();
    expect(a.getHistory()).toEqual([]);
  });

  it.each(Object.entries(ENTRY_POINTS))('%s() saves nothing of a failed turn', async (_name, turn) => {
    const db = new SqliteDbAdapter({ filename: ':memory:' });
    await turn(agent({ db, sessionId: 's' }), 'failed').catch(() => undefined);
    expect(await db.getMessages('s')).toEqual([]);

    await turn(agent({ db, sessionId: 's' }), 'next');
    expect(talk(server.requests[server.requests.length - 1])).toEqual(['user: next']);
  });

  it('restores the saved session once when the first turns overlap', async () => {
    const db = new SqliteDbAdapter({ filename: ':memory:' });
    await db.saveMessage({ id: '1', sessionId: 's', role: 'user', content: 'old', createdAt: 1 });
    const read = jest.spyOn(db, 'getMessages');
    const a = agent({ db, sessionId: 's' });
    await Promise.all([a.start('x'), a.start('y')]);
    expect(read).toHaveBeenCalledTimes(1);
    expect(a.getHistory().map((m) => m.content).filter((c) => c === 'old')).toHaveLength(1);
    expect(a.getHistory()).toHaveLength(5);
  });

  it.each(['start', 'chat'] as const)('%s() continues the history given to setHistory, not the saved one', async (method) => {
    const db = new SqliteDbAdapter({ filename: ':memory:' });
    await db.saveMessage({ id: '1', sessionId: 's', role: 'user', content: 'old', createdAt: 1 });
    const a = agent({ db, sessionId: 's' });
    a.setHistory([{ role: 'user', content: 'mine' }, { role: 'assistant', content: 'yes' }]);
    await a[method]('x');
    expect(talk(server.requests[0])).toEqual(['user: mine', 'assistant: yes', 'user: x']);
  });

  describe('work that is not a conversation', () => {
    it('a team member does not carry one task into the next, or one run into the next', async () => {
      const member = agent();
      const team = new AgentTeam({ agents: [member], tasks: ['first job', 'second job'], verbose: false } as any);
      await team.start();
      await team.start();
      expect(server.requests).toHaveLength(4);
      for (const body of server.requests) expect(talk(body)).toHaveLength(1);
      expect(member.getHistory()).toEqual([]);
    });

    it('a team task still sees the conversation the member already had', async () => {
      const member = agent();
      await member.start('my name is Ada');
      await new AgentTeam({ agents: [member], tasks: ['job'], verbose: false } as any).start();
      expect(talk(server.requests[1]).slice(0, 2)).toEqual(['user: my name is Ada', 'assistant: re my name is Ada']);
      expect(member.getHistory()).toHaveLength(2);
    });

    it('team tasks are not saved into the member\'s own session', async () => {
      const db = new SqliteDbAdapter({ filename: ':memory:' });
      const member = agent({ db, sessionId: 's' });
      await new AgentTeam({ agents: [member], tasks: ['job'], verbose: false } as any).start();
      expect(await db.getMessages('s')).toEqual([]);
    });

    it('a team used as a workflow step stays clean between runs, and steps do not mix', async () => {
      const inTeam = agent({ name: 'T' });
      const writer = agent({ name: 'W' });
      const team = new AgentTeam({ agents: [inTeam], tasks: ['team job'], verbose: false } as any);
      const run = () => new Workflow<string, any>('w')
        .addStep({ name: 'team', execute: async () => (await team.start())[0] })
        .addStep({ name: 'write', execute: async (input: any) => writer.chat(String(input)) })
        .run('go');
      await run();
      await run();
      const teamRequests = server.requests.filter((b) => lastUser(b).includes('team job') && !lastUser(b).startsWith('re '));
      expect(teamRequests).toHaveLength(2);
      for (const body of teamRequests) expect(talk(body)).toHaveLength(1);
      expect(inTeam.getHistory()).toEqual([]);
    });

    it('a scheduled check does not grow with every tick', async () => {
      const a = agent();
      const beat = new Heartbeat(a as any, { prompt: 'check' } as any);
      await (beat as any)._tick();
      await (beat as any)._tick();
      expect(talk(server.requests[1])).toEqual(['user: check']);
      expect(a.getHistory()).toEqual([]);
    });
  });
});

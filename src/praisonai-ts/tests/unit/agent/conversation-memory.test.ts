/**
 * Every way to run an agent keeps the same conversation: chat(), start(),
 * stream() and streamEvents() send the same history and save the same rows
 * (Python: start() and iter_stream() append to chat_history like chat()).
 *
 * Work that is not a conversation (team tasks, scheduled checks, routed
 * requests) must not collect one.
 */
import { startTinyChatServer, talk, type TinyChatServer } from '../../helpers/tiny-chat-server';
import { sleep, until } from '../../helpers/wait';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { Heartbeat } from '../../../src/agent/heartbeat';
import { Workflow } from '../../../src/workflows';
import { SqliteDbAdapter } from '../../../src/db/sqlite-adapter';
import { registerRuntime, unregisterRuntime } from '../../../src/runtime';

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
    it('does not send an earlier empty answer, which some providers refuse', async () => {
      const a = agent();
      a.setHistory([{ role: 'user', content: 'one' }, { role: 'assistant', content: '' }]);
      await turn(a, 'two');
      expect(talk(server.requests[0])).toEqual(['user: one', 'user: two']);
      expect(a.getHistory()).toHaveLength(4);
    });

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

  it('gives reflection the earlier tool calls together with their results', async () => {
    const a = agent({ reflection: true });
    const call = { id: 'c1', type: 'function', function: { name: 'look', arguments: '{}' } };
    a.setHistory([
      { role: 'user', content: 'one' },
      { role: 'assistant', content: null, tool_calls: [call] },
      { role: 'tool', content: 'seen', tool_call_id: 'c1', name: 'look' },
      { role: 'assistant', content: 'done' },
    ]);
    await a.chat('two');
    const critique = server.requests[1].messages;
    expect(critique.find((m: any) => m.tool_calls)?.tool_calls).toEqual([call]);
    expect(critique.find((m: any) => m.role === 'tool')).toMatchObject({ tool_call_id: 'c1', content: 'seen' });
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

  describe('a cancelled turn', () => {
    /** Reads events until `pending` has begun, then leaves. */
    const leave = async (events: AsyncIterable<unknown>, pending: Promise<unknown>) => {
      for await (const _ of events) { await pending; break; }
    };
    type Way = (a: Agent, stop: AbortController, pending: Promise<unknown>) => Promise<unknown>;
    const BY_SIGNAL: Record<string, Way> = {
      'chat() signal': (a, stop) => a.chat('q', undefined, stop.signal),
      'start() signal': (a, stop) => a.start('q', undefined, () => undefined, stop.signal),
      'stream() signal': async (a, stop) => { for await (const _ of a.stream('q', { signal: stop.signal })); },
      'streamEvents() signal': async (a, stop) => {
        for await (const e of a.streamEvents('q', { signal: stop.signal })) if (e.type === 'error') throw e.error;
      },
    };
    const BY_LEAVING: Record<string, Way> = {
      'leaving stream()': (a, _stop, pending) => leave(a.stream('q'), pending),
      'leaving streamEvents()': (a, _stop, pending) => leave(a.streamEvents('q'), pending),
    };

    /** Stops one turn while the model, the guardrail or the hook is at work; that step then ends well. */
    async function cancelDuring(step: 'model' | 'guardrail' | 'hook', way: Way, verdict: unknown = true, extra: Partial<SimpleAgentConfig> = {}) {
      let began!: () => void;
      const pending = new Promise<void>((done) => { began = done; });
      let release!: () => void;
      const released = new Promise<void>((done) => { release = done; });
      const wait = async (name: string) => { if (name === step) { began(); await released; } };
      await server.close();
      server = await startTinyChatServer(() => {
        if (step !== 'model') return { text: 'a' };
        began();
        return { text: 'a', waitFor: released };
      });
      const db = new SqliteDbAdapter({ filename: ':memory:' });
      const memory = { search: async () => [], add: jest.fn(async () => undefined) };
      const completed = jest.fn();
      const a = agent({
        db, sessionId: 's', memory: memory as any,
        guardrails: async () => { await wait('guardrail'); return verdict as boolean; },
        hooks: { agent_complete: async () => { completed(); await wait('hook'); return undefined as any; } },
        ...extra,
      });
      const stop = new AbortController();
      const outcome = way(a, stop, pending).then(() => undefined, (error) => error);
      await pending;
      stop.abort();
      if (way === BY_LEAVING['leaving stream()'] || way === BY_LEAVING['leaving streamEvents()']) await outcome;
      release();
      const error = await outcome;
      await until(() => a.lastStopReason); // a reader that left does not wait for the turn
      await sleep(20);
      return { a, error, completed, rows: await db.getMessages('s'), remembered: memory.add.mock.calls.length };
    }

    const nothingKept = async ({ a, rows, remembered }: Awaited<ReturnType<typeof cancelDuring>>) => {
      expect(a.lastStopReason).toBe('cancelled');
      expect(a.getHistory()).toEqual([]);
      expect(a.getResult()).toBeNull();
      expect(rows).toEqual([]);
      expect(remembered).toBe(0);
    };

    describe.each(['model', 'guardrail', 'hook'] as const)('while the %s is pending', (step) => {
      it.each(Object.entries(BY_SIGNAL))('by the %s is reported and leaves nothing behind', async (_name, way) => {
        const run = await cancelDuring(step, way);
        expect(run.error).toMatchObject({ name: 'AbortError', code: 'CANCELLED' });
        expect(run.completed).toHaveBeenCalledTimes(step === 'hook' ? 1 : 0);
        await nothingKept(run);
      });
      if (step === 'model') return;
      it.each(Object.entries(BY_LEAVING))('by %s leaves nothing behind', async (_name, way) => {
        // Without retries: with them stream() holds the answer until it is accepted.
        await nothingKept(await cancelDuring(step, way, true, { maxGuardrailRetries: 0 }));
      });
    });

    it('is cancelled, not blocked, when the guardrail then rejects, and the model is not asked again', async () => {
      const run = await cancelDuring('guardrail', BY_SIGNAL['chat() signal'], false, { maxGuardrailRetries: 2 });
      expect(run.error).toMatchObject({ code: 'CANCELLED' });
      expect(server.requests).toHaveLength(1);
      await nothingKept(run);
    });

    it('follows the signal of the agent, and is not cached', async () => {
      const stop = new AbortController();
      const db = new SqliteDbAdapter({ filename: ':memory:' });
      const a = agent({ db, sessionId: 's', cache: true, signal: stop.signal, guardrails: async () => { stop.abort(); return true; } });
      await expect(a.chat('q')).rejects.toMatchObject({ code: 'CANCELLED' });
      await expect(a.chat('q')).rejects.toMatchObject({ code: 'CANCELLED' });
      expect(await db.getMessages('s')).toEqual([]);
    });

    it('by a timeout signal is reported with the timeout as its cause', async () => {
      const a = agent({ guardrails: () => new Promise((done) => setTimeout(() => done(true), 150)) });
      await expect(a.chat('q', undefined, AbortSignal.timeout(75))).rejects.toMatchObject({
        code: 'CANCELLED', cause: { name: 'TimeoutError' },
      });
      expect(a.lastStopReason).toBe('cancelled');
      expect(a.getHistory()).toEqual([]);
    });

    it('during a reflection is cancelled', async () => {
      const stop = new AbortController();
      await server.close();
      server = await startTinyChatServer((_body, i) => { if (i === 1) stop.abort(); return { text: 'a' }; });
      const a = agent({ reflection: true });
      await expect(a.chat('q', undefined, stop.signal)).rejects.toMatchObject({ code: 'CANCELLED' });
      expect(a.lastStopReason).toBe('cancelled');
      expect(a.getHistory()).toEqual([]);
    });

    it('on a named runtime leaves nothing behind', async () => {
      const stop = new AbortController();
      registerRuntime('stopped-runtime', () => ({
        runtimeName: 'stopped-runtime', runtimeVersion: '1', capabilities: () => [], supports: () => true,
        runTurn: async () => { stop.abort(); return { content: 'a', metadata: {}, error: null }; },
      }) as any);
      try {
        const a = agent({ runtime: 'stopped-runtime' });
        await expect(a.chat('q', undefined, stop.signal)).rejects.toMatchObject({ code: 'CANCELLED' });
        expect(a.lastStopReason).toBe('cancelled');
        expect(a.getHistory()).toEqual([]);
      } finally {
        unregisterRuntime('stopped-runtime');
      }
    });

    it('on a managed backend leaves nothing behind', async () => {
      const backend = {
        execute: async () => 'ab',
        async *stream() { yield 'a'; await new Promise((done) => setTimeout(done, 5)); yield 'b'; },
      };
      const db = new SqliteDbAdapter({ filename: ':memory:' });
      const a = agent({ backend, db, sessionId: 's' } as any);
      for await (const _ of a.stream('q')) break;
      await until(() => a.lastStopReason);
      await sleep(20);
      expect(a.lastStopReason).toBe('cancelled');
      expect(a.getHistory()).toEqual([]);
      expect(await db.getMessages('s')).toEqual([]);
    });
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

  it('saves overlapping turns one after the other, in the order the agent remembers them', async () => {
    await server.close();
    let answer!: () => void;
    const waitFor = new Promise<void>((done) => { answer = done; });
    server = await startTinyChatServer((body) => ({ text: `re ${lastUser(body)}`, waitFor: lastUser(body) === 'slow' ? waitFor : undefined }));
    const db = new SqliteDbAdapter({ filename: ':memory:' });
    const a = agent({ db, sessionId: 's' });
    await Promise.all([a.chat('slow'), a.chat('quick').then(answer)]);
    expect((await db.getMessages('s')).map((r) => r.content)).toEqual(['quick', 're quick', 'slow', 're slow']);
    expect(a.getHistory().map((m) => m.content)).toEqual(['quick', 're quick', 'slow', 're slow']);
  });

  it('also when they end together and the store is slow', async () => {
    const db = new SqliteDbAdapter({ filename: ':memory:' });
    const save = db.saveMessage.bind(db);
    db.saveMessage = async (row) => { await new Promise((done) => setTimeout(done, 5)); return save(row); };
    const a = agent({ db, sessionId: 's' });
    const answers: Array<() => void> = [];
    (a as any).runTurn = (prompt: string) => new Promise((done) => { answers.push(() => done(`re ${prompt}`)); });
    const turns = Promise.all([a.chat('one'), a.chat('two')]);
    await until(() => answers.length === 2);
    for (const answer of answers) answer();
    await turns;
    expect((await db.getMessages('s')).map((r) => r.content)).toEqual(['one', 're one', 'two', 're two']);
  });

  it('gives every saved message its own time, also when turns start and end in the same millisecond', async () => {
    const db = new SqliteDbAdapter({ filename: ':memory:' });
    const save = db.saveMessage.bind(db);
    db.saveMessage = async (row) => { await new Promise((done) => setTimeout(done, 5)); return save(row); };
    const a = agent({ db, sessionId: 's' });
    (a as any).runTurn = async (prompt: string) => `re ${prompt}`;
    const clock = jest.spyOn(Date, 'now').mockReturnValue(1_800_000_000_000);
    try {
      await Promise.all([a.chat('one'), a.chat('two')]);
      await a.chat('three');
    } finally {
      clock.mockRestore();
    }
    const rows = await db.getMessages('s');
    expect(rows.map((r) => r.content)).toEqual(['one', 're one', 'two', 're two', 'three', 're three']);
    expect(new Set(rows.map((r) => r.createdAt)).size).toBe(6);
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

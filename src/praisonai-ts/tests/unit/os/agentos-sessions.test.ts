/** AgentOS keeps one conversation per session, over real HTTP on both sides. */
import * as fs from 'fs';
import * as http from 'http';
import type { AddressInfo } from 'net';
import * as os from 'os';
import * as path from 'path';
import { Agent, AgentOS, db as openDb } from '../../../src';
import { forkAgent } from '../../../src/agent/fork';
import { Handoff } from '../../../src/agent/handoff';

// The repo-wide openai mock would answer without a request being made.
jest.unmock('openai');

/** Node 18 has no async store, so seeds of overlapping runs cannot be told apart there. */
const itWithStore = 'getBuiltinModule' in process ? it : it.skip;

/** Asks the drivers, not the SDK: a broken adapter has to fail these tests, not skip them. */
const hasSqlite = [
  () => new (require('better-sqlite3'))(':memory:'),
  () => new (require('node:sqlite').DatabaseSync)(':memory:'),
].some((open) => {
  try {
    open().close();
    return true;
  } catch {
    return false;
  }
});
if (!hasSqlite && process.env.PRAISONAI_REQUIRE_SQLITE === '1') {
  throw new Error('PRAISONAI_REQUIRE_SQLITE=1 but neither better-sqlite3 nor node:sqlite can open a database');
}
const describeSqlite = hasSqlite ? describe : describe.skip;

interface ModelCall { messages: Array<{ role: string; content: any }>; tools?: any[] }

let model: http.Server;
let baseURL: string;
let calls: ModelCall[] = [];
/** Overrides the default echo answer for one test. */
let answer: (call: ModelCall) => { content?: string; tool?: { name: string; args: object }; delayMs?: number };

const listen = (server: http.Server) => new Promise<number>((resolve) => {
  server.listen(0, '127.0.0.1', () => resolve((server.address() as AddressInfo).port));
});
const texts = (call: ModelCall) => call.messages.filter((m) => m.role !== 'system').map((m) => String(m.content));
const lastText = (call: ModelCall) => texts(call)[texts(call).length - 1];

beforeAll(async () => {
  model = http.createServer((req, res) => {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      const call = JSON.parse(body) as ModelCall;
      calls.push(call);
      const { content, tool, delayMs = 0 } = answer(call);
      const message = tool
        ? { role: 'assistant', content: null, tool_calls: [{ id: 'c1', type: 'function', function: { name: tool.name, arguments: JSON.stringify(tool.args) } }] }
        : { role: 'assistant', content };
      setTimeout(() => {
        res.setHeader('content-type', 'application/json');
        res.end(JSON.stringify({ id: 'x', object: 'chat.completion', model: 'm', choices: [{ index: 0, message, finish_reason: tool ? 'tool_calls' : 'stop' }] }));
      }, delayMs);
    });
  });
  baseURL = `http://127.0.0.1:${await listen(model)}/v1`;
});
afterAll(() => new Promise((resolve) => model.close(resolve)));

let server: http.Server | undefined;
beforeEach(() => {
  calls = [];
  answer = (call) => ({ content: `re: ${lastText(call)}` });
});
afterEach(async () => {
  if (server) await new Promise((resolve) => server!.close(resolve));
  server = undefined;
});

const newAgent = (extra: object = {}) =>
  new Agent({ name: 'helper', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL, stream: false, verbose: false, ...extra } as any);

async function serve(agents: any[], config: object = {}) {
  server = http.createServer(new AgentOS({ agents, config }).getApp());
  const port = await listen(server);
  return async (message: string, session_id?: unknown, agent_name?: string) => {
    const res = await fetch(`http://127.0.0.1:${port}/api/chat`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ message, session_id, agent_name }),
    });
    return { status: res.status, body: await res.json() as any };
  };
}

describe('AgentOS sessions', () => {
  it('continues a session and keeps other sessions out of it', async () => {
    const agent = newAgent();
    const chat = await serve([agent]);
    await chat('alice one', 'alice');
    await chat('bob one', 'bob');
    const reply = await chat('alice two', 'alice');

    expect(reply.body).toEqual({ response: 're: alice two', agent_name: 'helper', session_id: 'alice' });
    expect(texts(calls[1])).toEqual(['bob one']);
    expect(texts(calls[2])).toEqual(['alice one', 're: alice one', 'alice two']);
    expect(agent.getHistory()).toEqual([]);
  });

  it('remembers nothing between requests without a session_id', async () => {
    const chat = await serve([newAgent()]);
    await chat('first');
    await chat('second', null);
    await chat('third', '');
    expect(calls.map(texts)).toEqual([['first'], ['second'], ['third']]);
  });

  it('starts sessions empty even when the agent was used before it was served', async () => {
    const agent = newAgent({ cache: true });
    await agent.chat('set-up talk');
    const chat = await serve([agent]);
    await chat('set-up talk', 's');
    expect(calls).toHaveLength(2);
    expect(texts(calls[1])).toEqual(['set-up talk']);
    expect(agent.getHistory()).toHaveLength(2);
  });

  it('separates overlapping requests, and runs one session in order', async () => {
    answer = (call) => ({ content: `re: ${lastText(call)}`, delayMs: lastText(call) === 'a1' ? 60 : 0 });
    const chat = await serve([newAgent()]);
    const replies = await Promise.all([chat('a1', 'a'), chat('b1', 'b'), chat('a2', 'a')]);
    expect(replies.map((r) => r.body.response)).toEqual(['re: a1', 're: b1', 're: a2']);
    const byLast = (text: string) => texts(calls.find((c) => lastText(c) === text)!);
    expect(byLast('b1')).toEqual(['b1']);
    expect(byLast('a2')).toEqual(['a1', 're: a1', 'a2']);
  });

  it('keeps built-in memory inside a session', async () => {
    const chat = await serve([newAgent({ memory: true })]);
    await chat('my code word is kiwi', 'alice');
    await chat('kiwi', 'bob');
    await chat('kiwi', 'alice');
    expect(JSON.stringify(calls[1].messages)).not.toContain('code word');
    expect(JSON.stringify(calls[2].messages[0])).toContain('code word');
  });

  it('keeps two agents with the same session_id apart', async () => {
    const chat = await serve([newAgent({ name: 'one' }), newAgent({ name: 'two' })]);
    await chat('to one', 's', 'one');
    await chat('to two', 's', 'two');
    expect(texts(calls[1])).toEqual(['to two']);
  });

  it('still runs tools and handoffs', async () => {
    const add = jest.fn((a: number, b: number) => a + b);
    Object.defineProperty(add, 'name', { value: 'add' });
    const expert = newAgent({ name: 'expert' });
    const agent = newAgent({
      toolFunctions: { add: ({ a, b }: any) => add(a, b) },
      handoffs: [new Handoff({ agent: expert as any })],
    });
    answer = (call) => {
      const last = lastText(call);
      if (last === 'sum') return { tool: { name: 'add', args: { a: 2, b: 3 } } };
      if (last === 'ask the expert' && call.tools) return { tool: { name: 'transfer_to_expert', args: { reason: 'r' } } };
      return { content: `re: ${last}` };
    };
    const chat = await serve([agent]);
    expect((await chat('sum', 's')).body.response).toBe('re: 5');
    // The expert receives this caller's message, not only the model's reason for the handoff.
    expect((await chat('ask the expert', 't')).body.response).toContain('ask the expert');
  });

  it('keeps at most maxSessions conversations, dropping the least recently used', async () => {
    const chat = await serve([newAgent()], { maxSessions: 2 });
    for (const id of ['a', 'b', 'a', 'c']) await chat(`from ${id}`, id);
    await chat('again', 'a');
    await chat('again', 'b');
    expect(texts(calls[4])).toHaveLength(5);
    expect(texts(calls[5])).toEqual(['again']);
  });

  it('loads a session from the agent db and saves it there', async () => {
    const rows: any[] = [{ sessionId: 'helper:old', role: 'user', content: 'earlier' }];
    const db = {
      getMessages: async (id: string) => rows.filter((r) => r.sessionId === id),
      saveMessage: async (m: any) => { rows.push(m); },
    };
    const chat = await serve([newAgent({ db })]);
    await chat('hello', 'old');
    await chat('hello', 'new');
    expect(texts(calls[0])).toEqual(['earlier', 'hello']);
    expect(texts(calls[1])).toEqual(['hello']);
    expect(rows.filter((r) => r.sessionId === 'helper:new')).toHaveLength(2);
  });

  it('loads a saved session also when the agent was used before it was served', async () => {
    const db = {
      getMessages: async (id: string) => (id === 'helper:old' ? [{ sessionId: id, role: 'user', content: 'earlier' }] : []),
      saveMessage: async () => undefined,
    };
    const agent = newAgent({ db });
    await agent.chat('set-up talk');
    const chat = await serve([agent]);
    await chat('hello', 'old');
    expect(texts(calls[1])).toEqual(['earlier', 'hello']);
  });

  describeSqlite(`agents that share one SQLite file${hasSqlite ? '' : ' -- SKIPPED, NOT PASSED (no usable SQLite driver)'}`, () => {
    let dir: string;
    let stores: Array<{ disconnect(): Promise<void> }>;
    beforeEach(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agentos-sessions-'));
      stores = [];
    });
    afterEach(async () => {
      for (const store of stores) await store.disconnect();
      fs.rmSync(dir, { recursive: true, force: true });
    });
    const open = () => {
      const store = openDb(`sqlite:${path.join(dir, 'chat.db')}`);
      stores.push(store);
      return store;
    };
    /** Serves new agents on a new connection, as a restarted process would. */
    const boot = async (...names: Array<string | undefined>) => {
      if (server) await new Promise((resolve) => server!.close(resolve));
      const db = open();
      return serve(names.map((name) => newAgent({ name, db })));
    };
    const lastCall = () => texts(calls[calls.length - 1]);

    it('keeps their saved chats apart, live and after a restart', async () => {
      let chat = await boot('billing', 'support');
      await chat('card 4242', 's', 'billing');
      expect((await chat('it crashes', 's', 'support')).body.session_id).toBe('s');
      expect(lastCall()).toEqual(['it crashes']);

      // The order in which the agents are served does not matter.
      chat = await boot('support', 'billing');
      await chat('and now?', 's', 'billing');
      expect(lastCall()).toEqual(['card 4242', 're: card 4242', 'and now?']);
      await chat('any news?', 's', 'support');
      expect(lastCall()).toEqual(['it crashes', 're: it crashes', 'any news?']);
    });

    it('does not mix up names and session ids that contain the separator', async () => {
      const chat = await boot('a', 'a:b', 'a%3Ab');
      await chat('one', 'b:c', 'a');
      await chat('two', 'c', 'a:b');
      expect(lastCall()).toEqual(['two']);
      await chat('three', 'c', 'a%3Ab');
      expect(lastCall()).toEqual(['three']);
    });

    it('continues the chat of an agent without a name after a restart', async () => {
      await (await boot(undefined))('hello', 's');
      await (await boot(undefined))('again', 's');
      expect(lastCall()).toEqual(['hello', 're: hello', 'again']);
    });

    it('leaves the history of an agent used outside AgentOS alone', async () => {
      const outside = () => newAgent({ name: 'billing', db: open(), sessionId: 's' });
      await outside().chat('from a script');
      await (await boot('billing'))('from a client', 's');
      expect(lastCall()).toEqual(['from a client']);
      await outside().chat('script again');
      expect(lastCall()).toEqual(['from a script', 're: from a script', 'script again']);
    });
  });

  itWithStore('a copy sends its own seed', async () => {
    const agent = newAgent();
    const seeds = [1, 2, 3];
    await Promise.all(seeds.map((seed) => forkAgent(agent).chat(`s${seed}`, undefined, undefined, { seed })));
    expect(calls.map((call: any) => `${lastText(call)}=${call.seed}`).sort()).toEqual(['s1=1', 's2=2', 's3=3']);
  });

  it('refuses a session_id that is not a short string', async () => {
    const chat = await serve([newAgent()]);
    expect((await chat('x', { a: 1 })).status).toBe(400);
    expect((await chat('x', { toString: null })).status).toBe(400);
    expect((await chat('x', 'y'.repeat(513))).status).toBe(400);
    expect((await chat('x', 42)).body.session_id).toBe(42);
  });

  describe('a class with #private members', () => {
    class Greeter extends Agent {
      #greeting = 'Hello';
      #turns = 0;
      async chat(prompt: any, ...rest: any[]): Promise<any> {
        return `${this.#greeting} ${++this.#turns}: ${await (super.chat as any)(prompt, ...rest)}`;
      }
    }
    const make = () => new Greeter({ name: 'greeter', instructions: 'Help.', llm: 'gpt-6-luna', apiKey: 'dummy', baseURL, stream: false, verbose: false } as any);

    it('is made by a function for each conversation', async () => {
      const chat = await serve([make]);
      expect((await chat('alice one', 'alice')).body).toEqual({ response: 'Hello 1: re: alice one', agent_name: 'greeter', session_id: 'alice' });
      expect((await chat('bob one', 'bob')).body.response).toBe('Hello 1: re: bob one');
      expect((await chat('alice two', 'alice')).body.response).toBe('Hello 2: re: alice two');
      expect(texts(calls[2])[0]).toBe('alice one');
      expect(texts(calls[1])).toEqual(['bob one']);
      expect((await chat('alone')).body.response).toBe('Hello 1: re: alone');
      expect(texts(calls[3])).toEqual(['alone']);
    });

    it('says what to do when it is given as an object', async () => {
      const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
      const reply = await (await serve([make()]))('hi', 's').finally(() => errors.mockRestore());
      expect(reply.status).toBe(500);
      expect(reply.body.error).toContain('#private members of the class Greeter');
      expect(reply.body.error).toContain('agents: [() => new Greeter()]');
    });
  });

  it('a function may make any object with chat(), one for each conversation', async () => {
    const make = () => { let turns = 0; return { name: 'counter', chat: async () => `turn ${++turns}` }; };
    const chat = await serve([make]);
    await chat('x', 'alice');
    expect((await chat('x', 'alice')).body.response).toBe('turn 2');
    expect((await chat('x', 'bob')).body.response).toBe('turn 1');
  });

  it('refuses a function that makes no agent', () => {
    expect(() => new AgentOS({ agents: [async () => newAgent()] })).toThrow('must return an agent');
  });

  it('serves an object that only has chat() as it is', async () => {
    const chat = await serve([{ name: 'plain', chat: async (m: string) => `plain ${m}` }]);
    expect((await chat('hi', 's')).body.response).toBe('plain hi');
  });
});

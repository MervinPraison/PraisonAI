/** The managed agent, against a local server that speaks the Managed Agents API. */
import { createServer, type Server, type ServerResponse } from 'http';
import type { AddressInfo } from 'net';
import { Agent } from '../../../src';
import { forkAgent } from '../../../src/agent/fork';
import { AnthropicManagedAgent, HostedAgent } from '../../../src/managed/anthropic';
import { isManagedBackend } from '../../../src/managed';

type Script = (s: FakeSession, text: string) => Promise<void> | void;

class FakeSession {
  history: any[] = [];
  streams = new Set<ServerResponse>();
  waiting: Array<(event: any) => void> = [];
  /** Called when a stream was opened. */
  opened?: () => void;
  constructor(readonly id: string, readonly nextId: () => string) {}
  /** Send an event to the open streams, and keep it as the real service does. */
  emit(event: any): any {
    const full = { id: this.nextId(), processed_at: 'now', ...event };
    this.history.push(full);
    for (const stream of this.streams) stream.write(`event: ${full.type}\ndata: ${JSON.stringify(full)}\n\n`);
    return full;
  }
  preview(event: any): void { for (const stream of this.streams) stream.write(`data: ${JSON.stringify(event)}\n\n`); }
  say(text: string): void { this.emit({ type: 'agent.message', content: [{ type: 'text', text }] }); }
  idle(type = 'end_turn'): void { this.emit({ type: 'session.status_idle', stop_reason: { type } }); }
  answer(): Promise<any> { return new Promise((resolve) => this.waiting.push(resolve)); }
}

/** Wait for something the server or the agent does, for two seconds at most. */
async function until(what: () => unknown): Promise<void> {
  for (const end = Date.now() + 2000; !what();) {
    if (Date.now() > end) throw new Error(`never: ${what}`);
    await new Promise((resolve) => setTimeout(resolve, 2));
  }
}

describe('AnthropicManagedAgent', () => {
  let server: Server;
  let baseUrl: string;
  let requests: Array<{ line: string; headers: any; body: any }>;
  let sessions: Map<string, FakeSession>;
  let script: Script;
  let n: number;

  beforeEach(async () => {
    requests = []; sessions = new Map(); n = 0;
    script = (s, text) => { s.say(`you said ${text}`); s.idle(); };
    server = createServer(async (req, res) => {
      let raw = '';
      for await (const part of req) raw += part;
      const body = raw ? JSON.parse(raw) : undefined;
      const url = new URL(req.url!, 'http://x');
      requests.push({ line: `${req.method} ${req.url}`, headers: req.headers, body });
      const reply = (status: number, json: unknown) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(json)); };
      if (req.headers['x-api-key'] !== 'sk-test') return reply(401, { type: 'error', error: { type: 'authentication_error', message: 'invalid x-api-key' } });
      if (!String(req.headers['anthropic-beta']).includes('managed-agents-2026-04-01')) return reply(404, {});
      const [, , kind, id, action, last] = url.pathname.split('/');
      if (kind === 'agents') return reply(200, { id: id ?? 'agent_1', version: id ? 2 : 1 });
      if (kind === 'environments') return reply(200, { id: 'env_1' });
      if (!id && req.method === 'POST') {
        const s = new FakeSession(`sesn_${sessions.size + 1}`, () => `sevt_${++n}`);
        sessions.set(s.id, s);
        return reply(200, { id: s.id, status: 'idle' });
      }
      if (!id) return reply(200, { data: [...sessions.keys()].map((each) => ({ id: each, status: 'idle', title: 't', other: 1 })) });
      const s = sessions.get(id)!;
      if (last === 'stream') {
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.write(': connected\n\n');
        s.streams.add(res);
        s.opened?.();
        res.on('close', () => s.streams.delete(res));
        return;
      }
      if (action === 'events' && req.method === 'GET') return reply(200, { data: s.history, next_page: null });
      if (action === 'events') {
        const [event] = body.events;
        if (event.type === 'user.message') {
          const own = { ...event, id: `sevt_${++n}` };
          reply(200, { data: [own] });
          s.emit(own);
          s.emit({ type: 'session.status_running' });
          await script(s, event.content[0].text);
          return;
        }
        reply(200, { data: [{ ...event, id: `sevt_${++n}` }] });
        s.waiting.shift()?.(event);
        return;
      }
      if (req.method === 'DELETE') { sessions.delete(id); return reply(200, {}); }
      return reply(200, { id, status: 'idle', title: 'PraisonAI session', usage: { input_tokens: 7, output_tokens: 3 } });
    });
    await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
    baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });
  afterEach(() => new Promise<void>((done) => { server.closeAllConnections(); server.close(() => done()); }));

  const make = (options: any = {}) => new AnthropicManagedAgent({ apiKey: 'sk-test', baseUrl, ...options });
  const posted = (path: string) => requests.filter((r) => r.line === `POST /v1/${path}`).map((r) => r.body);
  const events = (id = 'sesn_1') => posted(`sessions/${id}/events`).map((b) => b.events[0]);

  it('creates the agent, environment and session once, and keeps the conversation', async () => {
    const hosted = make({ config: { name: 'Coder', model: 'claude-opus-5-6', packages: { pip: ['pandas'] }, vaultIds: ['v1'] }, instructions: 'Be brief.' });
    const agent = new Agent({ instructions: 'x', verbose: false, backend: hosted });
    expect(await agent.chat('one')).toBe('you said one');
    expect(await agent.chat('two')).toBe('you said two');
    expect(posted('agents')).toEqual([{ name: 'Coder', model: 'claude-opus-5-6', system: 'Be brief.', tools: [{ type: 'agent_toolset_20260401' }] }]);
    expect(posted('environments')).toEqual([{ name: 'praisonai-env', config: { type: 'cloud', networking: { type: 'unrestricted' }, packages: { pip: ['pandas'] } } }]);
    expect(posted('sessions')).toEqual([{ agent: { type: 'agent', id: 'agent_1', version: 1 }, environment_id: 'env_1', title: 'PraisonAI session', vault_ids: ['v1'] }]);
    expect(isManagedBackend(hosted)).toBe(true);
    expect(HostedAgent).toBe(AnthropicManagedAgent);
    expect(JSON.stringify(hosted)).not.toContain('sk-test');
  });

  it('lets the agent hand work to the agents it lists, and to no others', async () => {
    const reviewer = { type: 'agent', id: 'agent_9', version: 2 };
    await make({ config: { callableAgents: [reviewer] } }).execute('hi');
    await make({ config: { callableAgents: [] } }).execute('hi');
    await make({ config: { multiagent: { type: 'multiagent_20261001' } } }).execute('hi');
    expect(posted('agents').map(({ multiagent }) => multiagent)).toEqual([
      {
        type: 'multiagent_20261001',
        subagents: { type: 'enabled', inline_agents: { type: 'disabled' }, predefined_agents: [reviewer] },
        workflows: { type: 'disabled' },
      },
      undefined,
      { type: 'multiagent_20261001' },
    ]);
    expect(JSON.stringify(posted('agents'))).not.toContain('callable_agents');
  });

  it('takes the instructions of the agent it is given to, and says that its tools are not used', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const tool = { name: 't', description: 'd', parameters: { type: 'object', properties: {} }, execute: async () => 'x' };
      await new Agent({ instructions: 'Speak French.', verbose: false, backend: make(), tools: [tool] as any }).chat('hi');
      expect(posted('agents')[0].system).toBe('Speak French.');
      expect(warn.mock.calls.flat().join()).toMatch(/own tools are not used/);
    } finally { warn.mockRestore(); }
  });

  it('streams text as it is written, once', async () => {
    script = (s) => {
      s.emit({ type: 'span.model_request_start' });
      s.preview({ type: 'event_start', event: { type: 'agent.message', id: 'm1' } });
      s.preview({ type: 'event_delta', event_id: 'm1', delta: { type: 'content_delta', index: 0, content: { type: 'text', text: 'Hel' } } });
      s.preview({ type: 'event_delta', event_id: 'm1', delta: { type: 'content_delta', index: 0, content: { type: 'text', text: 'lo' } } });
      s.emit({ type: 'agent.message', id: 'm1', content: [{ type: 'text', text: 'Hello there' }] });
      s.emit({ type: 'span.model_request_end', model_usage: { input_tokens: 5, output_tokens: 2 } });
      s.idle();
    };
    const hosted = make();
    const pieces: string[] = [];
    for await (const piece of hosted.stream('hi')) pieces.push(piece);
    expect(pieces).toEqual(['Hel', 'lo', ' there']);
    expect(hosted.totals).toEqual({ inputTokens: 5, outputTokens: 2 });
    expect(requests.some((r) => r.line.endsWith('/events/stream?event_deltas%5B%5D=agent.message'))).toBe(true);
  });

  it('asks before a call that waits for approval, and denies it when nobody can answer', async () => {
    script = async (s) => {
      s.emit({ type: 'agent.tool_use', id: 't0', name: 'read', input: {}, evaluated_permission: 'allow' });
      s.emit({ type: 'agent.tool_use', id: 't1', name: 'bash', input: { command: 'ls' }, evaluated_permission: 'ask' });
      s.idle('requires_action');
      const answer = await s.answer();
      s.say(answer.result);
      s.idle();
    };
    const asked: any[] = [];
    expect(await make({ onToolConfirmation: (call: any) => { asked.push(call); return true; } }).execute('go')).toBe('allow');
    expect(asked).toEqual([{ name: 'bash', input: { command: 'ls' }, toolUseId: 't1' }]);
    expect(events().at(-1)).toEqual({ type: 'user.tool_confirmation', tool_use_id: 't1', result: 'allow' });

    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    expect(await make().execute('go')).toBe('deny');
    expect(warn.mock.calls[0][0]).toMatch(/denied the tool call "bash"/);
    warn.mockRestore();
  });

  it('runs custom tools here, but never one that was denied', async () => {
    script = async (s) => {
      s.emit({ type: 'agent.custom_tool_use', id: 'c0', name: 'pay', input: {}, evaluated_permission: 'deny' });
      s.emit({ type: 'agent.custom_tool_use', id: 'c1', name: 'add', input: { a: 2, b: 3 } });
      const first = await s.answer();
      s.emit({ type: 'agent.custom_tool_use', id: 'c2', name: 'broken', input: {}, evaluated_permission: 'allow' });
      const second = await s.answer();
      s.say(`${first.content[0].text} ${second.is_error} ${second.content[0].text}`);
      s.idle();
    };
    const ran: string[] = [];
    const hosted = make({ onCustomTool: (name: string, input: any) => { ran.push(name); if (name === 'broken') throw new Error('no disk'); return { sum: input.a + input.b }; } });
    expect(await hosted.execute('go')).toBe('{"sum":5} true Error: no disk');
    expect(ran).toEqual(['add', 'broken']);
  });

  it('reads what it missed when the event stream closes early', async () => {
    script = (s) => {
      s.say('part one, ');
      setTimeout(() => {
        for (const stream of s.streams) stream.end();
        s.streams.clear();
        s.say('part two');
        s.idle();
      }, 30);
    };
    const hosted = make();
    expect(await hosted.execute('go')).toBe('part one, part two');
    script = (s) => { s.say('next'); s.idle(); };
    expect(await hosted.execute('go')).toBe('next');
  });

  it('reports why a turn failed', async () => {
    script = (s) => { s.emit({ type: 'session.error', error: { type: 'x', message: 'overloaded' } }); s.idle('retries_exhausted'); };
    await expect(make().execute('go')).rejects.toThrow('The managed agent failed: overloaded');
    script = (s) => { s.emit({ type: 'session.error', error: { message: 'MCP sign-in failed' } }); s.say('done without it'); s.idle(); };
    expect(await make().execute('go')).toBe('done without it');
    script = (s) => s.idle('budget_reached');
    await expect(make().execute('go')).rejects.toThrow(/budget/);
    script = () => undefined;
    await expect(make({ timeout: 0.1 }).execute('go')).rejects.toThrow(/No sign of life from the managed session for 0.1 s/);
    await expect(make({ apiKey: 'wrong' }).execute('go')).rejects.toThrow('Anthropic answered 401: invalid x-api-key');
    await expect(make({ apiKey: '' }).execute('go')).rejects.toThrow(/ANTHROPIC_API_KEY/);
  });

  it('cancelling a turn interrupts the agent, and the late end of it does not end the next turn', async () => {
    let first!: FakeSession;
    script = (s) => { first = s; s.say('working'); };
    const hosted = make();
    const agent = new Agent({ instructions: 'x', verbose: false, backend: hosted });
    const stop = new AbortController();
    const turn = agent.chat('long', undefined, stop.signal);
    turn.catch(() => undefined);
    await until(() => first);
    stop.abort();
    await expect(turn).rejects.toThrow();
    await until(() => events().some((e) => e.type === 'user.interrupt'));
    script = (s, text) => { s.say(`second ${text}`); s.idle(); };
    first.opened = () => first.idle();
    expect(await hosted.execute('go')).toBe('second go');
  });

  it('gives each copy of an agent a session of its own on the same agent and environment', async () => {
    const template = new Agent({ instructions: 'x', verbose: false, backend: make() });
    const [a, b] = [forkAgent(template, 'chat-a'), forkAgent(template, 'chat-b')];
    expect(await Promise.all([a.chat('1'), b.chat('2')])).toEqual(['you said 1', 'you said 2']);
    expect(sessions.size).toBe(2);
    expect(posted('agents')).toHaveLength(1);
  });

  it('saves, restores, updates, lists and deletes', async () => {
    const hosted = make();
    await hosted.execute('hi');
    const ids = await hosted.saveIds();
    expect(ids).toEqual({ agentId: 'agent_1', agentVersion: 1, environmentId: 'env_1', sessionId: 'sesn_1' });
    const later = make();
    later.restoreIds({ agent_id: 'agent_1', agent_version: 1, environment_id: 'env_1', session_id: 'sesn_1' });
    expect(await later.execute('again')).toBe('you said again');
    expect(posted('agents')).toHaveLength(1);
    expect(await later.retrieveSession()).toMatchObject({ id: 'sesn_1', usage: { input_tokens: 7 } });
    expect(await later.listSessions({ limit: 5 })).toEqual([{ id: 'sesn_1', status: 'idle', title: 't' }]);
    expect(requests.at(-1)!.line).toBe('GET /v1/sessions?agent_id=agent_1&limit=5');
    await later.updateAgent({ system: 'New.' });
    expect(posted('agents/agent_1')).toEqual([{ version: 1, system: 'New.' }]);
    expect(later.sessionId).toBeUndefined();
    await hosted.deleteSession();
    expect(sessions.size).toBe(0);
  });

  it('runOn: "anthropic" starts from the agent\'s own name, instructions and model', async () => {
    const saved = { fetch: globalThis.fetch, key: process.env.ANTHROPIC_API_KEY };
    process.env.ANTHROPIC_API_KEY = 'sk-test';
    globalThis.fetch = ((url: any, init: any) => saved.fetch(String(url).replace('https://api.anthropic.com', baseUrl), init)) as any;
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const agent = new Agent({ name: 'Ana', instructions: 'Speak French.', llm: 'anthropic/claude-sonnet-5-6', runOn: 'anthropic', verbose: false });
      expect(await agent.chat('hi')).toBe('you said hi');
      expect(posted('agents')[0]).toMatchObject({ name: 'Ana', system: 'Speak French.', model: 'claude-sonnet-5-6' });
      expect(agent.getManagedBackend()!.managedSessionId).toBe('sesn_1');
      expect(warn).not.toHaveBeenCalled();
      const tool = { name: 't', description: 'd', parameters: { type: 'object', properties: {} }, execute: async () => 'x' };
      new Agent({ instructions: 'x', runOn: 'anthropic', verbose: false, tools: [tool] as any });
      expect(warn.mock.calls[0][0]).toMatch(/own tools are not used/);
    } finally {
      warn.mockRestore();
      globalThis.fetch = saved.fetch;
      if (saved.key === undefined) delete process.env.ANTHROPIC_API_KEY; else process.env.ANTHROPIC_API_KEY = saved.key;
    }
  });
});

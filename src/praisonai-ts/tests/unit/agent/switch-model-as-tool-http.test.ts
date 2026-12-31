/** `agent.switchModel()` and `agent.asTool()` against a server that records every request. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';

let server: ModelServer;
let saved: string | undefined;
beforeAll(async () => {
  server = await startModelServer();
  saved = process.env.OPENAI_BASE_URL;
  process.env.OPENAI_BASE_URL = server.url;
});
afterAll(() => {
  if (saved === undefined) delete process.env.OPENAI_BASE_URL; else process.env.OPENAI_BASE_URL = saved;
  return server.close();
});
beforeEach(() => { server.requests.length = 0; });

const make = (config: object) => new Agent({ llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, ...config } as any);
const contents = (i: number) => server.requests[i].messages.map((m) => m.content);

describe('switchModel', () => {
  it('asks the new model with the same conversation, and does not serve the old model\'s cached answer', async () => {
    server.setScript((r) => ({ text: `from ${r.body.model}` }));
    const agent = make({ instructions: 'x', cache: true });
    await agent.chat('hi');
    agent.switchModel('gpt-6-luna');
    expect(agent.getModel()).toBe('gpt-6-luna');
    await expect(agent.chat('and now')).resolves.toBe('from gpt-6-luna');
    expect(contents(1).slice(1)).toEqual(['hi', 'from gpt-4o-mini', 'and now']);
    expect(server.requests[1].headers.authorization).toBe('Bearer k');
    await agent.clearHistory();
    await expect(agent.chat('hi')).resolves.toBe('from gpt-6-luna');
  });

  it('counts from the next request on when a tool does it', async () => {
    server.setScript([{ tools: [{ name: 'upgrade', args: {} }] }, { text: 'ok' }]);
    const agent: Agent = make({ instructions: 'x', tools: [function upgrade() { agent.switchModel('gpt-6-luna'); return 'done'; }] });
    await expect(agent.chat('hi')).resolves.toBe('ok');
    expect(server.requests.map((r) => r.body.model)).toEqual(['gpt-4o-mini', 'gpt-6-luna']);
  });

  it.each([
    ['anthropic/claude-sonnet-5', 'anthropic/claude-opus-5', '/v1/messages', 'claude-opus-5'],
    ['gpt-4o-mini', 'anthropic/claude-opus-5', '/v1/messages', 'claude-opus-5'],
    ['anthropic/claude-sonnet-5', 'gpt-4o-mini', '/v1/chat/completions', 'gpt-4o-mini'],
  ])('does so from %s to %s, at the address of its provider', async (from, to, path, model) => {
    const names = ['ANTHROPIC_BASE_URL', 'ANTHROPIC_API_KEY', 'OPENAI_API_KEY'];
    const before = names.map((name) => process.env[name]);
    names.forEach((name) => { process.env[name] = name.endsWith('URL') ? server.url : 'k'; });
    try {
      server.setScript([{ tools: [{ name: 'upgrade', args: {} }] }, { text: 'ok' }]);
      const agent: Agent = make({ instructions: 'x', llm: from, tools: [function upgrade() { agent.switchModel(to); return 'done'; }] });
      await expect(agent.chat('hi')).resolves.toBe('ok');
      expect(server.requests.map((r) => r.body.model)).toEqual([from.replace('anthropic/', ''), model]);
      expect(server.requests[1].path).toBe(path);
    } finally {
      names.forEach((name, i) => { if (before[i] === undefined) delete process.env[name]; else process.env[name] = before[i]; });
    }
  });

  it('holds when the client of the model before it is still being loaded', async () => {
    // The moment between two steps of the loading is found by trying each.
    for (let steps = 0; steps < 40; steps++) {
      const agent = make({ instructions: 'x', llm: 'anthropic/claude-sonnet-5' });
      const first = agent.getBackend();
      for (let step = 0; step < steps; step++) await Promise.resolve();
      agent.switchModel('anthropic/claude-opus-5');
      agent['_apiKey'] = 'k';
      await first;
      expect([steps, (await agent.getBackend()).modelId]).toEqual([steps, 'claude-opus-5']);
    }
  });

  it('does not take the key or the address to another provider', () => {
    const agent = make({ instructions: 'x' });
    agent.switchModel('anthropic/claude-sonnet-5-5');
    expect((agent as any)._apiKey).toBeUndefined();
    expect((agent as any)._baseURL).toBeUndefined();
  });

  it('goes back to its own server, key and headers with a model of the first provider', async () => {
    server.setScript(() => ({ text: 'ok' }));
    process.env.OPENAI_BASE_URL = 'http://127.0.0.1:9/not-this-one';
    process.env.OPENAI_API_KEY = 'env-key';
    try {
      const agent = make({ instructions: 'x' });
      for (const [away, back] of [['anthropic/claude-sonnet-5-5', 'gpt-4o-mini'], ['google/gemini-3.8-flash', 'openai/gpt-6-luna']]) {
        agent.switchModel(away);
        agent.switchModel(away.replace(/-5-5$/, '-5'));
        expect([(agent as any)._apiKey, (agent as any)._baseURL]).toEqual([undefined, undefined]);
        expect(Object.keys(agent)).not.toContain('_home'); // holds the key, so it stays out of what is printed
        agent.switchModel(back);
        await expect(agent.chat('hi')).resolves.toBe('ok');
      }
      expect(server.requests.map((r) => r.headers.authorization)).toEqual(['Bearer k', 'Bearer k']);
    } finally {
      process.env.OPENAI_BASE_URL = server.url;
      delete process.env.OPENAI_API_KEY;
    }
  });

  it.each([
    ['before the first turn', 0], ['after a turn', 1],
  ])('stays on its own server when no provider is named, %s', async (_when, turns) => {
    server.setScript(() => ({ text: 'ok' }));
    const elsewhere = await startModelServer(() => ({ text: 'not from here' }));
    process.env.OPENAI_BASE_URL = elsewhere.url;
    process.env.OPENAI_API_KEY = 'env-key';
    try {
      const agent = make({ instructions: 'x', llm: 'meta-llama/A' });
      for (let turn = 0; turn < turns; turn++) await agent.chat('hi');
      for (const model of ['foo', 'mistralai/B', 'gpt-4o-mini', 'meta-llama/C']) {
        agent.switchModel(model);
        await expect(agent.chat('hi')).resolves.toBe('ok');
        expect(server.requests.at(-1)).toMatchObject({ headers: { authorization: 'Bearer k' }, body: { model } });
      }
      agent.switchModel('mistralai/B');
      agent.switchModel('foo');
      await agent.chat('hi');
      expect(server.requests).toHaveLength(turns + 5);
      expect(elsewhere.requests).toHaveLength(0);
      agent.switchModel('openai/gpt-4o-mini');
      expect((agent as any)._baseURL).toBe(server.url);
    } finally {
      process.env.OPENAI_BASE_URL = server.url;
      delete process.env.OPENAI_API_KEY;
      await elsewhere.close();
    }
  });

  it.each([
    'anthropic/claude-sonnet-5',
    'claude/claude-sonnet-5',
    'amazon-bedrock/anthropic.claude-sonnet-4-5-v1:0',
    'bedrock/anthropic.claude-sonnet-4-5-v1:0',
    'aws/anthropic.claude-sonnet-4-5-v1:0',
  ])('leaves the server of another vendor, %s', async llm => {
    const agent = make({ instructions: 'x', llm });
    for (const model of ['gpt-4o-mini', 'gpt-6-luna', 'meta-llama/B']) {
      agent.switchModel(model);
      await agent.getBackend();
      expect([(agent as any)._apiKey, (agent as any)._baseURL]).toEqual([undefined, undefined]);
    }
  });

  it('uses the sign-in of `auth` again when it comes back', async () => {
    const { registerAuthProvider } = await import('../../../src/llm/auth');
    registerAuthProvider('switch-test', () => ({ apiKey: 'seat', baseURL: server.url, headers: { 'x-seat': '1' } }));
    server.setScript(() => ({ text: 'ok' }));
    const agent = make({ instructions: 'x', auth: 'switch-test', apiKey: undefined, baseURL: undefined });
    for (let i = 0; i < 2; i++) {
      agent.switchModel('anthropic/claude-sonnet-5-5');
      expect(agent.auth).toBeUndefined();
      agent.switchModel('gpt-4o-mini');
      await agent.chat('hi');
    }
    expect(server.requests.map((r) => [r.headers.authorization, r.headers['x-seat']])).toEqual([['Bearer seat', '1'], ['Bearer seat', '1']]);
  });

  it('refuses what is not a model name, and stays on its model', () => {
    const agent = make({ instructions: 'x' });
    expect(() => agent.switchModel('')).toThrow('must be a name');
    expect(agent.getModel()).toBe('gpt-4o-mini');
  });
});

describe('asTool', () => {
  it('gives the other agent only the input, and returns its answer', async () => {
    const researcher = make({ name: 'Deep-Researcher', instructions: 'Research topics' });
    server.setScript([{ text: 'earlier answer' }]);
    await researcher.chat('earlier question');
    server.requests.length = 0;

    const writer = make({ name: 'Writer', instructions: 'Write', tools: [researcher.asTool('Research a topic')] });
    server.setScript([
      { tools: [{ name: 'invoke_deep_researcher', args: { input: 'async Python' } }] },
      { text: 'findings' },
      { text: 'article' },
    ]);
    await expect(writer.start('Write about it')).resolves.toBe('article');
    expect(server.requests[0].body.tools[0].function).toEqual({
      name: 'invoke_deep_researcher', description: 'Research a topic',
      parameters: { type: 'object', properties: { input: { type: 'string', description: expect.any(String) } }, required: ['input'] },
    });
    expect(contents(1)).toEqual([expect.stringContaining('Research topics'), 'async Python']);
    expect(server.requests[2].messages.at(-1)).toMatchObject({ role: 'tool', content: 'findings' });
    expect(researcher.getHistory().map((m: any) => m.content)).toEqual(['earlier question', 'earlier answer']);
  });

  it('has a name and a description of its own', () => {
    const agent = make({ name: 'Coder', instructions: 'x' });
    expect(agent.asTool()).toMatchObject({ name: 'invoke_coder', description: 'Invoke Coder to complete a subtask and return the result' });
    expect(agent.asTool('d', 'code').name).toBe('code');
  });

  it('stops two agents that call each other', async () => {
    const a = make({ name: 'A', instructions: 'a' });
    const b = make({ name: 'B', instructions: 'b', tools: [a.asTool()] });
    (a as any).tools = (a as any).processToolInputs([b.asTool()], []);
    server.setScript((r) => {
      const done = r.messages.at(-1).role === 'tool';
      const target = r.body.tools?.[0].function.name;
      return done || !target ? { text: 'done' } : { tools: [{ name: target, args: { input: 'go' } }] };
    });
    await expect(b.chat('start')).resolves.toBe('done');
    expect(server.requests.length).toBeLessThan(8);
    expect(JSON.stringify(server.requests.map((r) => r.messages))).toContain('cycle detected');
  });
});

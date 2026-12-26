/** The model, address and settings of an agent whose turns run on a `runtime`, over a local model server. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { inspect } from 'node:util';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { Agent, PraisonAIRuntime, RuntimeResult } from '../../../src/index';

let server: ModelServer;
const saved = { url: process.env.OPENAI_BASE_URL, key: process.env.OPENAI_API_KEY };
beforeEach(async () => {
  server = await startModelServer(() => ({ text: 'done' }));
  process.env.OPENAI_BASE_URL = 'http://127.0.0.1:9/v1'; // nobody listens here
  delete process.env.OPENAI_API_KEY;
});
afterEach(async () => {
  for (const [name, value] of [['OPENAI_BASE_URL', saved.url], ['OPENAI_API_KEY', saved.key]] as const) {
    if (value === undefined) delete process.env[name];
    else process.env[name] = value;
  }
  await server.close();
  jest.restoreAllMocks();
});

it('the built-in runtime asks the model as the agent would', async () => {
  const seen: string[] = [];
  const agent = new Agent({
    instructions: 'x', verbose: false, runtime: true, apiKey: 'sk-of-the-agent', baseURL: server.url, attribution: true, name: 'Ada',
    llm: { model: 'gpt-4o-mini', temperature: 0.2, maxTokens: 77, topP: 0.5 },
    fetch: (input, init) => { seen.push(String(input)); return fetch(input, init); },
  });
  expect(await agent.chat('go')).toBe('done');
  const [{ body, headers }] = server.requests;
  expect(headers.authorization).toBe('Bearer sk-of-the-agent');
  expect(headers['x-agent-id']).toBe('Ada');
  expect(body).toMatchObject({ model: 'gpt-4o-mini', temperature: 0.2, max_tokens: 77, top_p: 0.5 });
  expect(seen).toEqual([`${server.url}/chat/completions`]);

  await agent.chat('go', undefined, undefined, { temperature: 0.9 });
  expect(server.requests[1].body.temperature).toBe(0.9);
});

it('configOverrides change the settings of the agent', async () => {
  await new Agent({
    instructions: 'x', verbose: false, apiKey: 'test', baseURL: server.url, llm: 'gpt-4o-mini',
    runtime: { configOverrides: { temperature: 0, max_tokens: 5 } },
  }).chat('go');
  expect(server.requests[0].body).toMatchObject({ temperature: 0, max_tokens: 5 });
});

it('another address in configOverrides does not get the key and the fetch of the agent', async () => {
  const other = await startModelServer(() => ({ text: 'other' }));
  const own = jest.fn(fetch);
  const ask = (configOverrides: object) => new Agent({
    instructions: 'x', verbose: false, fetch: own, runtime: { configOverrides },
    llm: { model: 'gpt-4o-mini', apiKey: 'sk-of-the-agent', baseURL: server.url },
  }).chat('go');
  try {
    expect(await ask({ baseURL: other.url, apiKey: 'sk-other' })).toBe('other');
    expect(await ask({ base_url: other.url })).toBe('other');
    expect(other.requests.map(({ headers }) => headers.authorization)).toEqual(['Bearer sk-other', expect.not.stringContaining('sk-of-the-agent')]);
    expect(own).not.toHaveBeenCalled();
    expect(await ask({ baseURL: server.url })).toBe('done');
    expect(server.requests[0].headers.authorization).toBe('Bearer sk-of-the-agent');
  } finally {
    await other.close();
  }
});

it('nor when the agent itself uses the usual address', async () => {
  const own = jest.fn(fetch);
  await new Agent({
    instructions: 'x', verbose: false, fetch: own, llm: 'gpt-4o-mini', apiKey: 'sk-of-the-agent', runtime: { configOverrides: { baseURL: server.url } },
  }).chat('go');
  expect(server.requests.map(({ headers }) => headers.authorization)).toEqual([expect.not.stringContaining('sk-of-the-agent')]);
  expect(own).not.toHaveBeenCalled();
});

it('the settings of a call, the skills and what the agent knows go along', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runtime-skill-'));
  try {
    fs.writeFileSync(path.join(dir, 'SKILL.md'), '---\nname: pdf\ndescription: Reads PDF files\n---\nUse it.');
    server.setScript(() => ({ text: '{"n":1}' }));
    const outputJson = { type: 'object', properties: { n: { type: 'number' } }, required: ['n'] };
    const agent = new Agent({
      instructions: 'x', verbose: false, runtime: true, apiKey: 'test', baseURL: server.url, llm: 'gpt-4o-mini', markdown: false, stream: false,
      skills: [dir], knowledge: { search: async () => [{ content: 'Paris is sunny', score: 1 }] } as never,
      templates: { prompt: 'Question: {input}' }, tools: [function weather(city: string) { return city; }],
    });
    await agent.chat('go', undefined, undefined, { toolChoice: 'required', seed: 5, attachments: ['https://pictures.example/a.png'] });
    await agent.chat('go', undefined, undefined, { tools: [], outputJson });
    const [{ body }, { body: second }] = server.requests;
    expect(body).toMatchObject({ tool_choice: 'required', seed: 5 });
    expect(body.tools.map((tool: any) => tool.function.name)).toEqual(['weather', 'read_skill_file']);
    expect(body.messages[0].content).toMatch(/Reads PDF files[^]*Paris is sunny/);
    expect(body.messages[0].content).not.toContain('markdown');
    expect(body.messages[1].content).toEqual([
      { type: 'text', text: 'Question: go' }, { type: 'image_url', image_url: { url: 'https://pictures.example/a.png' } },
    ]);
    expect(second.response_format.json_schema.schema).toEqual(outputJson);
  } finally {
    fs.rmSync(dir, { recursive: true });
  }
});

it('an agent without a system prompt has none there', async () => {
  await new Agent({
    instructions: 'x', verbose: false, runtime: true, apiKey: 'test', baseURL: server.url, llm: 'gpt-4o-mini', templates: { useSystemPrompt: false },
  }).chat('go');
  expect(server.requests[0].body.messages).toEqual([{ role: 'user', content: 'go' }]);
});

it('the answer passes the checks of the agent', async () => {
  const make = (options: object) => new Agent({
    instructions: 'x', verbose: false, runtime: true, apiKey: 'test', baseURL: server.url, llm: 'gpt-4o-mini', ...options,
  });
  await expect(make({ guardrails: [() => [false, 'too short']] }).chat('go')).rejects.toThrow('blocked the response: too short');
  expect(await make({ guardrails: [() => [true, 'DONE']] }).chat('go')).toBe('DONE');
  await expect(make({ outputSchema: { type: 'object' } }).chat('go')).rejects.toThrow('does not fit the output schema');

  class Mine extends PraisonAIRuntime {
    async runTurn(): Promise<RuntimeResult> { return new RuntimeResult({ content: 'plain text' }); }
  }
  await expect(make({ runtime: new Mine() }).chat('go', undefined, undefined, { outputJson: { type: 'object' } })).rejects.toThrow('does not fit the output schema');
});

it('says which options have no effect there', () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  const silent = process.env.PRAISONAI_PARITY_SILENT;
  delete process.env.PRAISONAI_PARITY_SILENT;
  try {
    new Agent({ instructions: 'x', verbose: false, runtime: true, maxBudget: 1, planning: false });
    expect(warn.mock.calls.flat()).toEqual([expect.stringContaining('option "maxBudget" has no effect here')]);
  } finally {
    if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
  }
});

it('a model object answers there too', async () => {
  const asked: unknown[] = [];
  const llm = {
    providerId: 'mine', modelId: 'm',
    generateText: async (options: unknown) => { asked.push(options); return { text: 'from the object', usage: {}, finishReason: 'stop' }; },
    streamText: async () => { throw new Error('not used'); },
  };
  expect(await new Agent({ instructions: 'x', verbose: false, runtime: true, stream: false, llm: llm as never }).chat('go')).toBe('from the object');
  expect(asked).toHaveLength(1);
});

it('runTurn() takes an address of its own', async () => {
  const result = await new PraisonAIRuntime().runTurn('go', { modelRef: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, temperature: 0.1, maxTokens: 9 });
  expect(result).toMatchObject({ content: 'done', error: null });
  expect(server.requests[0].body).toMatchObject({ temperature: 0.1, max_tokens: 9 });
});

it('a runtime of your own reads the key and the address by name, and the tools of toolsets', async () => {
  let given: any;
  class Mine extends PraisonAIRuntime {
    async runTurn(_prompt: string, options: any = {}): Promise<RuntimeResult> {
      given = options;
      return new RuntimeResult({ content: 'ok' });
    }
  }
  await new Agent({ instructions: 'x', verbose: false, runtime: new Mine(), apiKey: 'sk-secret-key', baseURL: server.url, toolsets: ['files'] }).chat('go');
  expect({ ...given }.agentConfig).toMatchObject({ apiKey: 'sk-secret-key', baseURL: server.url });
  expect(JSON.stringify(given) + inspect(given, { depth: 9 })).not.toContain('sk-secret-key');
  expect(given.tools.map((tool: any) => tool.function.name)).toContain('read_file');
});

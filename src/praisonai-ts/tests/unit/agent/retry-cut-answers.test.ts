/** `retry` and an answer whose connection broke off, over a real local server. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';

let server: ModelServer;
beforeEach(async () => {
  server = await startModelServer();
  (['log', 'warn', 'error'] as const).forEach((level) => jest.spyOn(console, level).mockImplementation(() => undefined));
});
afterEach(async () => {
  delete process.env.PRAISONAI_BACKEND;
  jest.restoreAllMocks();
  await server.close();
});

const MODELS = {
  openai: () => ({ llm: 'gpt-4o-mini', baseURL: server.url }),
  responses: () => ({ llm: { model: 'gpt-6-luna', api: 'responses' as const }, baseURL: server.url }),
  anthropic: () => ({ llm: 'anthropic/claude-sonnet-4-5', baseURL: server.url }),
  gemini: () => ({ llm: 'google/gemini-3-pro', baseURL: server.geminiUrl }),
  'the ai package': () => {
    process.env.PRAISONAI_BACKEND = 'ai-sdk';
    return { llm: 'anthropic/claude-sonnet-4-5', baseURL: server.url };
  },
};
type Vendor = keyof typeof MODELS;
const VENDORS = Object.keys(MODELS) as Vendor[];
const retry = { maxRetries: 2, baseDelay: 0.001, maxDelay: 0.002 };

function agentWith(script: ModelScript, config: Partial<SimpleAgentConfig> = {}, vendor: Vendor = 'openai'): Agent {
  server.setScript(script);
  return new Agent({ instructions: 'x', apiKey: 'test', verbose: false, retry, ...MODELS[vendor](), ...config });
}

/** What a caller sees who reads the answer in each of the three ways, and that nothing of it is shown twice. */
const WAYS: Record<string, (agent: Agent) => Promise<string>> = {
  start: (agent) => agent.start('hi'),
  stream: async (agent) => {
    let text = '';
    for await (const token of agent.stream('hi')) text += token;
    return text;
  },
  streamEvents: async (agent) => {
    let text = '';
    for await (const event of agent.streamEvents('hi')) {
      if (event.type === 'text') text += event.delta;
      if (event.type === 'error') throw event.error;
    }
    return text;
  },
};
const EACH = VENDORS.flatMap((vendor) => Object.keys(WAYS).flatMap((way) => (['end', 'reset'] as const).map((cutWith) => [vendor, way, cutWith] as const)));

it.each(EACH)('asks again when no word had arrived (%s, %s, %s)', async (vendor, way, cutWith) => {
  const agent = agentWith([{ text: 'lost', cutAfter: 0, cutWith }, { text: 'the whole answer' }], {}, vendor);
  expect(await WAYS[way](agent)).toBe('the whole answer');
  expect(server.requests).toHaveLength(2);
  expect(server.requests[1].body).toEqual(server.requests[0].body);
  expect(agent.lastStopReason).toBe('completed');
});

it.each(['stream', 'streamEvents'])('does not when the caller has seen a part (%s)', async (way) => {
  const agent = agentWith([{ text: 'half an answer', cutAfter: 1 }, { text: 'whole' }]);
  await expect(WAYS[way](agent)).rejects.toMatchObject({ code: 'INCOMPLETE', partialText: 'half ' });
  expect(server.requests).toHaveLength(1);
});

it('does when a part had arrived that nobody has seen', async () => {
  expect(await agentWith([{ text: 'half an answer', cutAfter: 1 }, { text: 'whole' }]).start('hi')).toBe('whole');
  expect(server.requests).toHaveLength(2);
});

it('gives up after maxRetries', async () => {
  await expect(agentWith(() => ({ cutAfter: 0 })).start('hi')).rejects.toMatchObject({ code: 'INCOMPLETE' });
  expect(server.requests).toHaveLength(3);
});

it.each<[string, Partial<SimpleAgentConfig>]>([
  ['without retry', { retry: undefined }],
  ['when shouldRetry says no', { retry: { ...retry, shouldRetry: () => false } }],
])('fails as before %s', async (_, config) => {
  await expect(agentWith([{ cutAfter: 0, cutWith: 'end' }, { text: 'whole' }], config).start('hi')).rejects.toMatchObject({ code: 'INCOMPLETE' });
  expect(server.requests).toHaveLength(1);
});

it.each(VENDORS)('runs no tool twice, and none whose call was cut (%s)', async (vendor) => {
  let paid = 0;
  const pay = { type: 'function', function: { name: 'pay', parameters: { type: 'object', properties: { amount: { type: 'number' } } } } };
  const call = { name: 'pay', args: { amount: 5 } };
  const agent = agentWith([
    { tools: [call], cutInToolArgs: true }, { tools: [call] }, { cutAfter: 0, cutWith: 'end' }, { text: 'paid' },
  ], { tools: [pay], toolFunctions: { pay: () => `payment ${++paid}` } }, vendor);
  expect(await agent.start('pay')).toBe('paid');
  expect(paid).toBe(1);
  expect(server.requests).toHaveLength(4);
  expect(server.requests[3].body).toEqual(server.requests[2].body);
});

/** A request carries a `temperature` when someone chose one, and none otherwise, on every way to a model. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { createOpenAI } from '@ai-sdk/openai';
import { Agent, createProvider, tool } from '../../../src';
import { EnhancedAgent } from '../../../src/agent/enhanced';
import { OpenAIService } from '../../../src/llm/openai-service';
import { Logger } from '../../../src/utils/logger';

let server: ModelServer;
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => { server.requests.length = 0; });

const weather = tool({
  name: 'weather', description: 'Weather in a city',
  parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
  execute: async () => 'sunny',
} as any);

const ways: Array<[string, () => object]> = [
  ['OpenAI', () => ({ model: 'gpt-4o-mini' })],
  ['OpenAI Responses', () => ({ model: 'gpt-4o-mini', api: 'responses' })],
  ['Claude', () => ({ model: 'anthropic/claude-haiku-4-5' })],
  ['Gemini', () => ({ model: 'google/gemini-2.5-flash', baseURL: server.geminiUrl })],
];
const sent = () => server.requests.map(({ body }) => (body.generationConfig ?? body).temperature);
const withTemperature = (settings: any, temperature: number) => ({ ...settings, llm: { model: settings.model, temperature }, model: undefined });
const make = (settings: object) => new Agent({
  instructions: 'x', verbose: false, apiKey: 'test', baseURL: server.url, tools: [weather], ...settings,
} as any);

describe.each(ways)('%s', (_name, settings) => {
  describe.each([false, true])('stream: %s', (stream) => {
    beforeEach(() => server.setScript((_request, index) =>
      index === 0 ? { tools: [{ name: 'weather', args: { city: 'Paris' } }] } : { text: 'ok' }));

    it('leaves it to the model', async () => {
      await make({ ...settings(), stream }).chat('q');
      expect(sent()).toEqual([undefined, undefined]);
      expect(server.requests[0].rawBody).not.toContain('temperature');
    });

    it.each([0, 0.7])('sends %s from the agent, and from one call', async (temperature) => {
      await make({ ...withTemperature(settings(), temperature), stream }).chat('q');
      await make({ ...settings(), stream }).chat('q', { temperature });
      expect(new Set(sent())).toEqual(new Set([temperature]));
    });
  });

  it('leaves it to the model for an answer with a schema', async () => {
    server.setScript(() => ({ text: '{"city":"Paris"}' }));
    const schema = { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] };
    await make({ ...settings(), tools: undefined }).chat('q', { outputJson: schema });
    expect(server.requests.length).toBeGreaterThan(0);
    expect(server.requests.map((r) => r.rawBody).join()).not.toContain('"temperature"');
  });
});

it('sends none to a reasoning model that takes one only without reasoning, and 0.7 when asked', async () => {
  server.setScript(() => ({ text: 'ok' }));
  await make({ model: 'gpt-6-luna', tools: undefined }).chat('q');
  await make({ llm: { model: 'gpt-6-luna', temperature: 0.7 }, tools: undefined }).chat('q');
  const [plain, chosen] = server.requests.map((r) => r.body);
  expect(plain).not.toHaveProperty('temperature');
  expect(plain).not.toHaveProperty('reasoning_effort');
  expect(chosen).toMatchObject({ temperature: 0.7, reasoning_effort: 'none' });
});

describe('a temperature that turns reasoning off', () => {
  let warn: jest.SpyInstance;
  beforeEach(() => { warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined); });
  afterEach(() => warn.mockRestore());
  const said = () => warn.mock.calls.map(([text]) => String(text)).filter((text) => text.includes('reasoning is off'));
  const luna = { model: 'gpt-6-luna', tools: undefined };

  it('is said once for each agent, also for the temperature of one call', async () => {
    server.setScript(() => ({ text: 'ok' }));
    const agent = make({ name: 'Ada', llm: { model: 'gpt-6-luna', temperature: 0.7 }, tools: undefined });
    await agent.chat('q');
    await agent.chat('q');
    expect(said()).toEqual([expect.stringContaining('Agent Ada: gpt-6-luna')]);
    const other = make(luna);
    await other.chat('q');
    expect(said()).toHaveLength(1);
    await other.chat('q', { temperature: 0.2 });
    expect(said()).toHaveLength(2);
  });

  it('is not said when something else decides, or nothing changes', async () => {
    server.setScript(() => ({ text: 'ok' }));
    await make(luna).chat('q');
    await make({ ...luna, reasoningEffort: 'off' }).chat('q', { temperature: 0.7 });
    await make({ ...luna, tools: [weather] }).chat('q', { temperature: 0.7 }); // the tools turn it off
    await make({ ...luna, model: 'gpt-4o-mini' }).chat('q', { temperature: 0.7 });
    await make({ ...luna, model: 'o3-mini' }).chat('q', { temperature: 0.7 });
    expect(said()).toEqual([]);
  });

  it('is said with tools on the Responses API, where they do not turn it off', async () => {
    server.setScript(() => ({ text: 'ok' }));
    await make({ llm: { model: 'gpt-6-luna', api: 'responses', temperature: 0.7 } }).chat('q');
    expect(server.requests[0].body.reasoning).toMatchObject({ effort: 'none' });
    expect(said()).toHaveLength(1);
  });
});

it('does the same for an AI SDK model', async () => {
  server.setScript(() => ({ text: 'ok' }));
  const model = () => createOpenAI({ apiKey: 'test', baseURL: server.url }).chat('gpt-4o-mini');
  await make({ model: model(), tools: undefined, stream: false }).chat('q');
  await make({ model: model(), tools: undefined, stream: false }).chat('q', { temperature: 0.7 });
  expect(sent()).toEqual([undefined, 0.7]);
});

it('does the same for providers, OpenAIService and EnhancedAgent used alone', async () => {
  server.setScript(() => ({ text: 'ok' }));
  const messages = [{ role: 'user' as const, content: 'q' }];
  const config = { apiKey: 'test', baseUrl: server.url };
  const openai = createProvider('openai/gpt-4o-mini', config);
  await openai.generateText({ messages });
  for await (const _ of await openai.streamText({ messages })) { /* read to the end */ }
  await createProvider('anthropic/claude-haiku-4-5', config).generateText({ messages });
  await createProvider('google/gemini-2.5-flash', { ...config, baseUrl: server.geminiUrl }).generateText({ messages });
  const service = new OpenAIService('gpt-4o-mini', { apiKey: 'test', baseURL: server.url });
  await service.generateChat(messages);
  await service.streamChat(messages, undefined, () => {});
  await new EnhancedAgent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, verbose: false } as any).chat('q');
  expect(sent()).toEqual(Array(7).fill(undefined));
});

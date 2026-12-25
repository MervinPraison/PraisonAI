/** A request carries a `temperature` when someone chose one, and none otherwise, on every way to a model. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { createOpenAI } from '@ai-sdk/openai';
import { Agent, createProvider, tool } from '../../../src';
import { EnhancedAgent } from '../../../src/agent/enhanced';
import { OpenAIService } from '../../../src/llm/openai-service';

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

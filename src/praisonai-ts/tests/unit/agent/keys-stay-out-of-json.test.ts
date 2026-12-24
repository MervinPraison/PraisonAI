import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { inspect } from 'node:util';
import { Agent, AgentTeam, OCRAgent, RealtimeAgent } from '../../../src/index';
import { BaseLLM } from '../../../src/llm';
import { OpenAIService } from '../../../src/llm/openai';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import { GoogleProvider } from '../../../src/llm/providers/google';
import { AISDKBackend } from '../../../src/llm/providers/ai-sdk/backend';

const KEY = 'sk-not-for-logs';
let server: ModelServer;
beforeAll(async () => { server = await startModelServer(() => ({ text: 'hello' })); });
afterAll(async () => { await server.close(); });

const expectHidden = (value: object) => {
  expect(JSON.stringify(value)).not.toContain(KEY);
  expect(inspect(value, { depth: 10 })).not.toContain(KEY);
};

it.each(['gpt-6-luna', 'anthropic/claude-x', 'google/gemini-x'])('an agent on %s, and its team, after a chat', async (llm) => {
  const agent = new Agent({ instructions: 'Help.', llm, apiKey: KEY, baseURL: server.url, verbose: false, retry: { maxRetries: 0 } });
  expect(await agent.chat('hi')).toBe('hello');
  expectHidden(agent);
  expectHidden(new AgentTeam({ agents: [agent], tasks: ['say hi'], verbose: false }));
});

it.each<[string, () => object]>([
  ['OpenAIService', () => new OpenAIService('gpt-6-luna', { apiKey: KEY })],
  ['AnthropicProvider', () => new AnthropicProvider('claude-x', { apiKey: KEY })],
  ['GoogleProvider without retries', () => new GoogleProvider('gemini-x', { apiKey: KEY }).withMaxRetries(0)],
  ['AISDKBackend without retries', () => new AISDKBackend('openai/gpt-x', { providers: { openai: { apiKey: KEY } } }).withMaxRetries(0)],
  ['BaseLLM', () => new BaseLLM({ model: 'gpt-6-luna', apiKey: KEY })],
  ['RealtimeAgent', () => new RealtimeAgent({ apiKey: KEY })],
  ['OCRAgent', () => new OCRAgent({ apiKey: KEY })],
])('%s', (_name, make) => expectHidden(make()));

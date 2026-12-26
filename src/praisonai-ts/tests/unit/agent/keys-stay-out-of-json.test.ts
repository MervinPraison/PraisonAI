import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { inspect } from 'node:util';
import {
  Agent, AgentTeam, CodeAgent, CohereReranker, ContextAgent, PromptExpanderAgent, QueryRewriterAgent, JobsClient, OCRAgent, OpenAIVoiceProvider, PineconeVectorStore, QdrantVectorStore,
  RealtimeAgent, SlackBot, WeaviateVectorStore,
} from '../../../src/index';
import { EnhancedAgent } from '../../../src/agent/enhanced';
import { NeonPostgresAdapter } from '../../../src/db/postgres';
import { UpstashRedisAdapter } from '../../../src/db/redis';
import { MCPClient } from '../../../src/mcp';
import { MCPServer } from '../../../src/mcp/server';
import { LangSmithObservabilityAdapter } from '../../../src/observability/adapters/external/langsmith';
import { HTTPSink } from '../../../src/telemetry/integration';
import { MCP } from '../../../src/tools/mcp';
import { MCPHttpStreaming } from '../../../src/tools/mcpHttpStreaming';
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
  ['RealtimeAgent', () => new RealtimeAgent({ apiKey: KEY, headers: { Authorization: KEY } })],
  ['MCP', () => new MCP('http://127.0.0.1:9/mcp', 'http-streaming', false, { headers: { Authorization: KEY } })],
  ['MCPHttpStreaming', () => new MCPHttpStreaming('http://127.0.0.1:9/mcp', false, { headers: { Authorization: KEY } })],
  ['MCPClient', () => new MCPClient({ serverUrl: 'http://127.0.0.1:9', apiKey: KEY })],
  ['MCPServer', () => new MCPServer({ authToken: KEY })],
  ['HTTPSink', () => new HTTPSink({ endpoint: 'http://127.0.0.1:9', headers: { Authorization: KEY } })],
  ['LangSmithObservabilityAdapter', () => new LangSmithObservabilityAdapter({ name: 'langsmith', apiKey: KEY })],
  ['UpstashRedisAdapter', () => new UpstashRedisAdapter({ url: 'http://127.0.0.1:9', token: KEY })],
  ['NeonPostgresAdapter', () => new NeonPostgresAdapter({ connectionString: `postgres://u:${KEY}@127.0.0.1/db` })],
  ['SlackBot', () => new SlackBot({ botToken: KEY })],
  ['CodeAgent', () => new CodeAgent({ apiKey: KEY })],
  ['ContextAgent', () => new ContextAgent({ instructions: 'x', apiKey: KEY })],
  ['EnhancedAgent', () => new EnhancedAgent({ instructions: 'x', apiKey: KEY })],
  ['PromptExpanderAgent', () => new PromptExpanderAgent({ apiKey: KEY })],
  ['QueryRewriterAgent', () => new QueryRewriterAgent({ apiKey: KEY })],
  ['OCRAgent', () => new OCRAgent({ apiKey: KEY, ocr: { apiKey: KEY } })],
  ['OpenAIVoiceProvider', () => new OpenAIVoiceProvider({ apiKey: KEY })],
  ['CohereReranker', () => new CohereReranker({ apiKey: KEY })],
  ['PineconeVectorStore', () => new PineconeVectorStore({ apiKey: KEY })],
  ['QdrantVectorStore', () => new QdrantVectorStore({ url: 'http://127.0.0.1:9', apiKey: KEY })],
  ['WeaviateVectorStore', () => new WeaviateVectorStore({ host: '127.0.0.1:9', apiKey: KEY })],
  ['JobsClient', () => new JobsClient({ baseUrl: 'http://127.0.0.1:9', apiKey: KEY })],
])('%s', (_name, make) => expectHidden(make()));

it('BaseLLM once it has built its client and picked a failover profile', async () => {
  const llm = new BaseLLM({ model: 'gpt-6-luna', apiKey: KEY, baseURL: server.url });
  await (llm as any).getClient();
  (llm as any).initialProfile = { name: 'main', apiKey: KEY };
  expect((llm as any).client).toBeTruthy();
  expectHidden(llm);
});

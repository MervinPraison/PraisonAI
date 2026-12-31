/** The address and the key of a model under every name they go by. A name that is missed sends key and prompts to OpenAI. */
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import {
  Agent, AgentTeam, AudioAgent, CodeAgent, ContextAgent, DeepResearchAgent, EmbeddingAgent, ImageAgent, OCRAgent, PlanningAgent,
  PromptExpanderAgent, QueryRewriterAgent, RouterAgent, VisionAgent, registerAuthProvider,
} from '../../../src';
import { EnhancedAgent } from '../../../src/agent/enhanced';

interface Server { url: string; seen: Array<{ path: string; key?: string; body: any }>; close(): void }

async function startServer(): Promise<Server> {
  const seen: Server['seen'] = [];
  const server = http.createServer((req, res) => {
    let text = '';
    req.on('data', (chunk) => { text += chunk; });
    req.on('end', () => {
      const path = req.url!;
      const body = JSON.parse(text || '{}');
      seen.push({ path, key: req.headers.authorization?.replace('Bearer ', ''), body });
      const message = { role: 'assistant', content: '1. One step' };
      if (body.stream) {
        res.setHeader('content-type', 'text/event-stream');
        const chunk = { id: 'c', object: 'chat.completion.chunk', model: 'm', choices: [{ index: 0, delta: message, finish_reason: 'stop' }] };
        return res.end(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`);
      }
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify(
        path.endsWith('/embeddings') ? { data: [{ index: 0, embedding: [1, 0] }], model: 'e', usage: { prompt_tokens: 1, total_tokens: 1 } }
        : path.endsWith('/ocr') ? { pages: [{ index: 0, markdown: 'read' }], model: 'o' }
        : { id: 'c', object: 'chat.completion', model: 'm', choices: [{ index: 0, message, finish_reason: 'stop' }] }));
    });
  });
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`, seen, close: () => { server.closeAllConnections(); server.close(); } };
}

let named: Server;
let openai: Server;
const before = { ...process.env };
beforeAll(async () => {
  [named, openai] = await Promise.all([startServer(), startServer()]);
  Object.assign(process.env, { OPENAI_BASE_URL: openai.url, OPENAI_API_KEY: 'openai-key', MISTRAL_API_KEY: 'mistral-key' });
});
afterAll(() => { process.env = before; named.close(); openai.close(); });
beforeEach(() => { named.seen.length = openai.seen.length = 0; });
afterEach(() => jest.restoreAllMocks());

const quiet = { instructions: 'x', verbose: false, stream: false };
const NAMES = [['apiKey', 'baseURL'], ['apiKey', 'baseUrl'], ['api_key', 'base_url'], ['api_key', 'api_base'], ['apiKey', 'apiBase']];

describe.each(NAMES)('%s and %s', (key, address) => {
  const mine = () => ({ [key]: 'my-key', [address]: named.url }) as any;
  const model = () => ({ model: 'my-model', ...mine() });

  const cases: Record<string, () => Promise<unknown>> = {
    'llm of an Agent': () => new Agent({ ...quiet, llm: model() }).chat('q'),
    'llm of an Agent without a model': () => new Agent({ ...quiet, llm: mine() }).chat('q'),
    'an Agent': () => new Agent({ ...quiet, llm: 'my-model', ...mine() }).chat('q'),
    'the planner of an Agent': () => new Agent({ ...quiet, llm: model(), planning: { llm: 'my-model', ...mine() } }).chat('q'),
    'a PlanningAgent': () => new PlanningAgent({ llm: 'my-model', verbose: false, ...mine() }).createPlan('q'),
    'a VisionAgent': () => new VisionAgent({ llm: 'my-model', verbose: false, ...mine() }).ask('q', 'https://example.com/a.png'),
    'an ImageAgent': () => new ImageAgent({ llm: 'openai/my-model', ...mine() }).chat('q'),
    'an EmbeddingAgent': () => new EmbeddingAgent({ verbose: false, ...mine() }).embed('q'),
    'the settings of an EmbeddingAgent': () => new EmbeddingAgent({ verbose: false, embedding: mine() }).embed('q'),
    'an AudioAgent': () => new AudioAgent({ model: 'tts-local', ...mine() }).speak('q'),
    'the settings of an AudioAgent': () => new AudioAgent({ model: 'tts-local', audio: mine() }).speak('q'),
    'an OCRAgent': () => new OCRAgent({ verbose: false, ...mine() }).extract('https://example.com/a.pdf'),
    'the settings of an OCRAgent': () => new OCRAgent({ verbose: false, ocr: mine() }).extract('https://example.com/a.pdf'),
    'a DeepResearchAgent': () => new DeepResearchAgent({ llm: 'my-model', provider: 'litellm', searchTool: async () => [], ...mine() }).research('q'),
    'a RouterAgent': () => new RouterAgent({ ...quiet, models: ['my-model'], ...mine() }).start('q'),
    'a CodeAgent': () => new CodeAgent({ llm: 'my-model', verbose: false, ...mine() }).explain('q'),
    'a ContextAgent': () => new ContextAgent({ instructions: 'x', llm: 'my-model', ...mine() }).chat('q'),
    'a PromptExpanderAgent': () => new PromptExpanderAgent({ llm: 'my-model', ...mine() }).expand('q'),
    'a QueryRewriterAgent': () => new QueryRewriterAgent({ llm: 'my-model', ...mine() }).rewrite('q'),
    'a QueryRewriterAgent with tools': () => new QueryRewriterAgent({ llm: 'my-model', tools: [function look() { return 1; }], ...mine() }).rewrite('q'),
    'an EnhancedAgent': () => new EnhancedAgent({ instructions: 'x', llm: 'my-model', verbose: false, ...mine() }).chat('q'),
    'one model of a RouterAgent': () => new RouterAgent({ ...quiet, models: { 'my-model': mine() } }).start('q'),
  };

  it.each(Object.keys(cases))('%s', async (name) => {
    await cases[name]();
    expect(openai.seen).toEqual([]);
    expect(named.seen.length).toBeGreaterThan(0);
    expect(new Set(named.seen.map((request) => request.key))).toEqual(new Set(['my-key']));
  });

  it.each(['managerLlm', 'planning'])('%s of a team', async (option) => {
    const members = [new Agent({ ...quiet, name: 'A', llm: 'member-model' })];
    const team = new AgentTeam({
      agents: members, tasks: ['one', 'two'], verbose: false,
      ...(option === 'planning' ? { planning: { llm: model(), autoApprove: true } } : { process: 'hierarchical', managerLlm: model() }),
    } as any);
    await team.start().catch(() => undefined); // this manager never chooses a task
    expect(named.seen.map(({ key: used, body }) => [used, body.model])).toContainEqual(['my-key', 'my-model']);
    expect(openai.seen.map(({ body }) => body.model)).not.toContain('my-model');
  });
});

it('keeps the settings in Python\'s spelling, and the SDK\'s own name when both are given', async () => {
  await new Agent({ ...quiet, llm: { model: 'm', base_url: 'http://127.0.0.1:1/v1', baseURL: named.url, api_key: 'k', max_tokens: 7, top_p: 0.5 } as any }).chat('q');
  expect(named.seen[0]).toMatchObject({ key: 'k', body: { model: 'm', max_tokens: 7, top_p: 0.5 } });
});

it('sends nothing when the provider named in auth has no key', async () => {
  registerAuthProvider('my-seat', () => ({}));
  const agent = new Agent({ ...quiet, llm: 'gpt-4o-mini', auth: 'my-seat' });
  await expect(agent.chat('q')).rejects.toThrow(/"my-seat" returned no apiKey/);
  expect(openai.seen).toEqual([]);
});

it('names a field of llm that nothing reads, once', () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  const silent = process.env.PRAISONAI_PARITY_SILENT;
  delete process.env.PRAISONAI_PARITY_SILENT;
  try {
    for (let i = 0; i < 2; i++) new Agent({ ...quiet, llm: { model: 'm', bseURL: named.url, base_url: named.url } as any });
    expect(warn.mock.calls.map(([text]) => text)).toEqual([expect.stringMatching(/Agent llm: nothing reads bseURL\. Valid fields: .*baseURL/)]);
    expect(() => new Agent({ llm: { bseURL: named.url } as any })).toThrow(/unsupported value/);
  } finally {
    if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
  }
});

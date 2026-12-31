/** RouterAgent that chooses a model for each question, over real HTTP. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { RouterAgent } from '../../../src/agent/router';
import { ModelRouter } from '../../../src/llm/model-router';

let server: ModelServer;
const saved = { ...process.env };
beforeEach(async () => {
  for (const name of Object.keys(process.env)) if (/_(API_KEY|HOST)$|MODEL|BACKEND|BASE_URL/.test(name)) delete process.env[name];
  server = await startModelServer(() => ({ text: 'ok', usage: { prompt: 900, completion: 100 } }));
});
afterEach(async () => {
  process.env = { ...saved };
  await server.close();
});
const asked = () => server.requests.map(({ body }) => body.model);

it('ModelRouter chooses by difficulty, needs, price and size', () => {
  const router = new ModelRouter();
  expect(router.selectModel('What is 2+2?')).toBe('gpt-6-luna');
  expect(router.selectModel('Refactor this code')).toBe('deepseek/deepseek-flash');
  expect(router.selectModel('Refactor this code', { requiredCapabilities: ['vision'] })).toBe('gemini/gemini-3.8-flash');
  expect(router.selectModel('Prove the theorem', { budgetConscious: false, contextSize: 1040000 })).toBe('gemini/gemini-3.8-flash');
  expect(router.selectModel('Prove the theorem', { budgetConscious: false, contextSize: 300000 })).toBe('claude-sonnet-5-5');
  expect(router.selectModel('Prove the theorem', { contextSize: 300000, allowedModels: ['claude-opus-5-5'] })).toBe('claude-opus-5-5');
  // Longer than any model takes: the default model, as for every task without a match.
  expect(router.selectModel('Prove the theorem', { contextSize: 1500000 })).toBe('gpt-6-luna');
  expect(new ModelRouter({ preferredProviders: ['anthropic'] }).selectModel('Explain rain')).toBe('claude-haiku-4-5-20251001');
  expect(new ModelRouter({ costThreshold: 0, defaultModel: 'mine' }).selectModel('Explain rain')).toBe('mine');
  // gpt-4o ends in January 2027: a model that stays does the hard work of those who have OpenAI only.
  expect(router.selectModel('Refactor this code', { allowedModels: ['gpt-6-luna', 'gpt-6-sol', 'gpt-4o'] })).toBe('gpt-6-sol');
  expect(new ModelRouter({ preferredProviders: ['openai'], models: router.models.filter(({ provider }) => provider === 'openai') }).selectModel('Refactor this code')).toBe('gpt-6.2-sol');
  // Only easier models allowed: the nearest one.
  expect(router.selectModel('Prove the theorem', { allowedModels: ['gpt-6-luna', 'openai/gpt-4o'] })).toBe('openai/gpt-4o');
  expect(() => router.selectModel('hi', { allowedModels: ['x', 'y'] })).toThrow('needs a profile');
  expect(router.estimateCost('openai/gpt-4o', 2000)).toBeCloseTo(0.0125);
});

it('never auto-selects retiring gpt-4o or gpt-4o-mini, while still allowing them when explicitly named', async () => {
  const tasks = [
    'What is 2+2?',
    'Summarize this article',
    'Implement and debug a parser',
    'Deep dive research and system design',
  ];
  for (const preferredProviders of [undefined, ['openai']]) {
    const router = new ModelRouter({ preferredProviders });
    for (const task of tasks) {
      for (const budgetConscious of [true, false]) {
        const chosen = router.selectModel(task, { budgetConscious });
        expect(['gpt-4o', 'gpt-4o-mini']).not.toContain(chosen);
      }
    }
  }
  // Even if a pool contains only retiring profiles with autoSelect: false, auto-selection falls back instead of picking them.
  const retiringOnly = new ModelRouter({
    models: new ModelRouter().models.filter(({ name }) => name === 'gpt-4o' || name === 'gpt-4o-mini'),
    defaultModel: 'gpt-6-luna',
  });
  expect(retiringOnly.selectModel('What is 2+2?')).toBe('gpt-6-luna');
  expect(retiringOnly.selectModel('Refactor this code')).toBe('gpt-6-luna');
  // Explicit naming still resolves and selects them.
  expect(retiringOnly.selectModel('What is 2+2?', { allowedModels: ['gpt-4o-mini'] })).toBe('gpt-4o-mini');
  expect(retiringOnly.selectModel('Refactor this code', { allowedModels: ['gpt-4o'] })).toBe('gpt-4o');
  // RouterAgent without an explicit `models` list never auto-selects retiring models either.
  process.env.OPENAI_API_KEY = 'k';
  for (const routingStrategy of ['auto', 'cost-optimized', 'performance-optimized'] as const) {
    const agent = new RouterAgent({ routingStrategy });
    for (const task of tasks) {
      expect(['gpt-4o', 'gpt-4o-mini']).not.toContain(await agent.selectModel(task));
    }
  }
});

it('answers easy questions with the cheap model and hard ones with the strong one', async () => {
  const router = new RouterAgent({ name: 'R', instructions: 'Be brief', models: ['gpt-6-luna', 'claude-opus-5-5'], apiKey: 'k', baseURL: server.url });
  expect(await router.chat('What is 2+2?')).toBe('ok');
  await router.start('Prove this theorem');
  expect(asked()).toEqual(['gpt-6-luna', 'claude-opus-5-5']);
  expect(server.requests[1].headers.authorization).toBe('Bearer k');
  expect(JSON.stringify(server.requests[1].messages)).toContain('What is 2+2?');
  const report = router.getUsageReport();
  expect(report).toMatchObject({ agentName: 'R', totalCalls: 2, modelUsage: { 'claude-opus-5-5': { calls: 1, tokens: 1000 } } });
  expect(report.totalCostEstimate).toBeCloseTo(0.0123);
  expect(JSON.stringify(router)).not.toContain('"k"');
});

it('streams, keeps to one model while tools run, and gives each model its own settings', async () => {
  server.setScript((request) => (request.toolMessages.length ? { text: 'sunny today' } : { tools: [{ name: 'weather', args: {} }] }));
  const router = new RouterAgent({
    models: { 'gpt-6-luna': {}, 'gpt-4o': { baseUrl: server.url, apiKey: 'own', temperature: 0.1 } },
    primaryModel: 'gpt-6-luna',
    tools: [{ name: 'weather', description: 'Weather', parameters: { type: 'object', properties: {} }, execute: async () => 'sunny' }] as any,
  });
  let text = '';
  for await (const chunk of router.agent!.stream('Solve the weather')) text += chunk;
  expect(text).toContain('sunny today');
  expect(asked()).toEqual(['gpt-4o', 'gpt-4o']);
  expect(server.requests[0].body.temperature).toBe(0.1);
  expect(server.requests[0].headers.authorization).toBe('Bearer own');
});

it('uses the fallback model when the chosen one fails', async () => {
  server.setScript((request) => (request.body.model === 'gpt-4o' ? { status: 400, error: { message: 'gone' } } : { text: 'saved' }));
  const router = new RouterAgent({ models: ['gpt-6-luna', 'gpt-4o'], apiKey: 'k', baseURL: server.url });
  expect(await router.chat('Debug this code')).toBe('saved');
  expect(asked()).toEqual(['gpt-4o', 'gpt-6-luna']);
});

it('manual stays with the primary model, performance-optimized takes the strongest', async () => {
  const models = ['gpt-6-luna', 'gpt-4o'];
  expect(await new RouterAgent({ models, routingStrategy: 'manual', primaryModel: 'gpt-4o' }).selectModel('hi')).toBe('gpt-4o');
  expect(await new RouterAgent({ models, routingStrategy: 'performance-optimized' }).selectModel('Explain rain')).toBe('gpt-4o');
});

it('without models it uses the table, as far as there are keys', async () => {
  process.env.ANTHROPIC_API_KEY = 'a';
  expect(await new RouterAgent().selectModel('What is 2+2?')).toBe('claude-haiku-4-5-20251001');
  process.env.GEMINI_API_KEY = 'g';
  expect(await new RouterAgent().selectModel('Refactor this code')).toBe('gemini/gemini-3.8-flash');
});

it('says so when options do not work together, and leaves the routes list alone', () => {
  const agent = { name: 'a', chat: async () => 'x' } as any;
  const routes = [{ agent, condition: () => true, priority: 1 }, { agent, condition: () => true, priority: 2 }];
  const before = [...routes];
  new RouterAgent({ routes });
  expect(routes).toEqual(before);
  expect(() => new RouterAgent({ routes, models: ['x'] } as any)).toThrow('does not work together with routes');
  expect(() => new RouterAgent({ routingStrategy: 'best' as any })).toThrow('Unknown routingStrategy');
});

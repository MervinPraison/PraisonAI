import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { plannerCredentials } from '../../../src/agent/features/planner-credentials';

/** `planning` asks a second agent for the plan: it must be able to sign in like the first. */
describe('the planner uses the credentials of its agent', () => {
  let own: ModelServer;
  let fromEnv: ModelServer;
  const saved = { ...process.env };
  const reply = () => ({ text: '1. first\n2. second' });

  beforeEach(async () => {
    [own, fromEnv] = await Promise.all([startModelServer(reply), startModelServer(reply)]);
    process.env.OPENAI_API_KEY = 'env-key';
    process.env.OPENAI_BASE_URL = fromEnv.url;
  });
  afterEach(async () => {
    process.env = { ...saved };
    await Promise.all([own.close(), fromEnv.close()]);
  });

  it.each([[true], ['gpt-4o'], [{ maxSteps: 3 }]] as const)('planning: %j', async (planning) => {
    const seen: string[] = [];
    const agent = new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'agent-key', baseURL: own.url, planning, verbose: false,
      fetch: ((url: any, init: any) => { seen.push(String(url)); return fetch(url, init); }) as typeof fetch,
    });
    await agent.start('build it');
    expect(fromEnv.requests).toHaveLength(0);
    // The plan, its two steps and the report.
    expect(own.requests.map((r) => r.headers.authorization)).toEqual(Array(4).fill('Bearer agent-key'));
    expect(seen).toHaveLength(4);
    expect(agent.lastPlan?.steps).toHaveLength(2);
  });

  it('works without any key in the environment', async () => {
    delete process.env.OPENAI_API_KEY;
    delete process.env.OPENAI_BASE_URL;
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'agent-key', baseURL: own.url, planning: true, verbose: false });
    await expect(agent.start('build it')).resolves.toContain('first');
  });

  it('lets the planner have credentials of its own', async () => {
    const agent = new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'agent-key', baseURL: own.url, verbose: false,
      planning: { apiKey: 'planner-key', baseURL: fromEnv.url },
    });
    await agent.start('build it');
    expect(fromEnv.requests.map((r) => r.headers.authorization)).toEqual(['Bearer planner-key']);
    expect(own.requests).toHaveLength(3);
  });

  it('never sends a key to another provider', () => {
    const key = { apiKey: 'k' };
    expect(plannerCredentials('anthropic/claude-sonnet-4-5', 'gpt-4o', key)).toEqual({});
    expect(plannerCredentials('gpt-4o', 'claude-sonnet-4-5', key)).toEqual({});
    expect(plannerCredentials('gpt-4o', 'openai/gpt-4o-mini', key)).toEqual(key);
    // A server of the user's own can serve any model that is not addressed to another provider.
    const proxy = { apiKey: 'k', baseURL: 'http://127.0.0.1/v1' };
    expect(plannerCredentials('gpt-4o', 'claude-sonnet-4-5', proxy)).toEqual(proxy);
    expect(plannerCredentials('gpt-4o', 'anthropic/claude-sonnet-4-5', proxy)).toEqual({});
  });
});

/** The limits of an agent in a YAML workflow (Python: `max_iter`, `max_execution_time`, `execution:`). Over a real local server. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { YAMLWorkflowParser } from '../../../src/workflows/yaml-parser';

let server: ModelServer;
const env = { ...process.env };
beforeEach(async () => {
  server = await startModelServer();
  Object.assign(process.env, { OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'test' });
  jest.spyOn(console, 'error').mockImplementation(() => undefined);
});
afterEach(async () => {
  jest.restoreAllMocks();
  process.env = { ...env };
  await server.close();
});

let looked = 0;
const run = (limits: string, script: ModelScript, head = 'agents:\n  ann:\n    llm: gpt-4o-mini\n    tools: [look]\n') => {
  server.setScript(script);
  looked = 0;
  const parser = new YAMLWorkflowParser({ look: () => `seen ${++looked}` } as any);
  return parser.parseString(`name: w\n${head}${limits}`).run('go');
};
/** What the failed step of a run says. */
const failure = async (...args: Parameters<typeof run>) =>
  [...(await run(...args)).context.stepResults.values()].map((step) => step.error?.message).join();
const steps = 'steps:\n  - agent: ann\n    action: go\n';
const tools: ModelScript = ({ body }) => (body.tool_choice === 'none' ? { text: 'enough' } : { tools: [{ name: 'look', args: {} }] });

describe('limits of a YAML agent', () => {
  it.each([
    ['max_iter', `    max_iter: 3\n${steps}`],
    ['execution', `    execution:\n      max_iter: 3\n${steps}`],
    ['the flat key first', `    max_iter: 3\n    execution:\n      max_iter: 9\n${steps}`],
  ])('counts steps: %s', async (_, yaml) => {
    expect((await run(yaml, tools)).output).toBe('enough');
    expect(server.requests).toHaveLength(4);
    expect(looked).toBe(3);
  });

  it('stops at max_execution_time', async () => {
    expect(await failure(`    max_execution_time: 0.05\n${steps}`, () => ({ hang: true }))).toMatch(/time limit of 0\.05 s/);
  });

  it('reads them from `roles` too', async () => {
    const roles = 'roles:\n  ann:\n    role: Ann\n    goal: g\n    backstory: b\n    llm: gpt-4o-mini\n';
    expect(await failure('    max_execution_time: 0.05\n    tasks:\n      t:\n        description: go\n', () => ({ hang: true }), roles)).toMatch(/time limit/);
  });

  it.each([['false', 1], ['off', 1], ['2', 3], ['yes', 4]])('asks for the rest of a cut answer as output_continuation: %s says', async (setting, requests) => {
    await run(`    execution:\n      output_continuation: ${setting}\n${steps}`, () => ({ text: 'a ', finish: 'length' }));
    expect(server.requests).toHaveLength(requests);
  });

  it('keeps to max_budget', async () => {
    expect(await failure(`    execution:\n      max_budget: 0.0001\n${steps}`, () => ({ text: 'ok' }))).toMatch(/budget/);
    expect(server.requests).toHaveLength(0);
    expect((await run(`    execution:\n      max_budget: 0.0001\n      on_budget_exceeded: warn\n${steps}`, () => ({ text: 'ok' }))).output).toBe('ok');
  });
});

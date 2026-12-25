/** The tools of an agent whose turns run on a `runtime`, over a local model server. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent, ApprovalManager, PraisonAIRuntime, RuntimeResult, tool } from '../../../src/index';
import type { AgentEvent } from '../../../src/agent/simple';

let server: ModelServer;
const saved = { url: process.env.OPENAI_BASE_URL, key: process.env.OPENAI_API_KEY };
const ran: unknown[] = [];
beforeEach(async () => {
  jest.spyOn(console, 'error').mockImplementation(() => undefined); // refused calls are logged
  server = await startModelServer();
  // The built-in runtime makes an agent of its own, which reads these.
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'test';
  ran.length = 0;
});
afterEach(async () => {
  for (const [name, value] of [['OPENAI_BASE_URL', saved.url], ['OPENAI_API_KEY', saved.key]] as const) {
    if (value === undefined) delete process.env[name];
    else process.env[name] = value;
  }
  await server.close();
  jest.restoreAllMocks();
});

const weather = tool({
  name: 'weather', description: 'Weather',
  parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
  execute: ({ city }: { city: string }) => { ran.push(city); return `Sunny in ${city}`; },
});
const make = (options: object = {}) => new Agent({ instructions: 'x', llm: 'gpt-4o-mini', verbose: false, runtime: true, tools: [weather], ...options });
const askFor = (name: string) => server.setScript([{ tools: [{ name, args: { city: 'Paris' }, id: 'c1' }] }, { text: 'done' }]);
const told = () => server.requests[1].toolMessages[0].content;

it('run, with the events of the call', async () => {
  askFor('weather');
  const events: AgentEvent[] = [];
  expect(await make().start('go', undefined, () => undefined, undefined, event => events.push(event))).toBe('done');
  expect(server.requests[0].body.tools).toEqual([weather.toOpenAITool()]);
  expect(told()).toBe('Sunny in Paris');
  expect(events).toEqual(expect.arrayContaining([
    { type: 'tool_call', callId: 'c1', name: 'weather', args: { city: 'Paris' } },
    { type: 'tool_result', callId: 'c1', name: 'weather', ok: true, output: 'Sunny in Paris' },
  ]));
});

it('run when they are given for one call', async () => {
  askFor('lookup');
  await make({ tools: undefined }).chat('go', undefined, undefined, { tools: [function lookup(city: string) { return `in ${city}`; }] });
  expect(told()).toBe('in Paris');
});

it('pass the approval of the agent first', async () => {
  const approval = new ApprovalManager();
  approval.onApprovalRequest(async () => false);
  askFor('weather');
  await make({ approval }).chat('go');
  expect(told()).toBe('Error: Tool call "weather" was denied by the approval gate.');
  expect(ran).toEqual([]);
});

it('are given to a runtime of your own, which builds its answer with RuntimeResult', async () => {
  const seen: unknown[] = [];
  class Mine extends PraisonAIRuntime {
    async runTurn(_prompt: string, options: any = {}): Promise<RuntimeResult> {
      seen.push(options.tools[1]);
      return new RuntimeResult({ content: await options.tools[0].execute({ city: 'Rome' }) });
    }
  }
  const search = { type: 'web_search' };
  expect(await make({ runtime: new Mine(), tools: [weather, search] }).chat('go')).toBe('Sunny in Rome');
  expect(seen).toEqual([search]);
});

it('a runtime object that lacks something is refused by name', () => {
  const runTurn = async () => new RuntimeResult({ content: 'x' });
  expect(() => make({ runtime: { runtimeName: 'mine', runTurn } })).toThrow(/^The runtime object lacks: runtimeVersion, capabilities\(\), supports\(\), streamTurn\(\)/);
  expect(make({ runtime: { requiredCapabilities: [] } }).getRuntime()?.config.runtime).toBe('praisonai');
});

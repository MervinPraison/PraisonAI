import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { clearDisplayCallbacks, displayError, displayToolCall, registerDisplayCallback as registerDisplay } from '../../../src/display';
import { clearAllCallbacks, registerDisplayCallback, unregisterDisplayCallback, type DisplayCallbackData } from '../../../src/hooks/callbacks';
import { sharedHooks } from '../../../src/hooks/manager';

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(); });
afterEach(async () => {
  clearAllCallbacks();
  clearDisplayCallbacks();
  jest.restoreAllMocks();
  await server.close();
});
const agent = () => new Agent({
  name: 'Bot', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, retry: { maxRetries: 0 },
  tools: [function look() { return 'seen'; }],
});

it('an Agent fires the display callbacks that Python fires', async () => {
  const told: DisplayCallbackData[] = [];
  const types = ['interaction', 'error', 'tool_call', 'llm_start', 'llm_end'];
  for (const type of types) registerDisplayCallback(type, (data) => { told.push(data); }, type === 'interaction');
  server.setScript([{ tools: [{ name: 'look', args: {} }] }, { text: 'done' }, { status: 400, error: { message: 'bad' } }]);

  await agent().chat('go');
  expect(told.map(({ type }) => type)).toEqual(['llm_start', 'llm_end', 'tool_call', 'llm_start', 'llm_end', 'interaction']);
  expect(told[2]).toMatchObject({ agentName: 'Bot', toolName: 'look', metadata: { result: 'seen' } });
  expect(told[5]).toMatchObject({ agentName: 'Bot', content: 'done', metadata: { prompt: 'go' } });

  await expect(agent().chat('go')).rejects.toThrow('bad');
  expect(told.at(-1)).toMatchObject({ type: 'error', content: expect.stringContaining('bad') });
});

it('a callback that fails does not reach the agent, and one taken out costs nothing', async () => {
  const log = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  const fail = async () => { throw new Error('mine'); };
  registerDisplayCallback('interaction', fail);
  server.setScript([{ text: 'done' }]);
  expect(await agent().chat('go')).toBe('done');
  expect(log).toHaveBeenCalledWith(expect.stringContaining('interaction'), expect.objectContaining({ message: 'mine' }));
  unregisterDisplayCallback('interaction', fail);
  registerDisplayCallback('my_own_type', fail);
  expect(sharedHooks).toEqual([]);
});

it('registerDisplay(fn, true) gets the messages too', async () => {
  const log = jest.spyOn(console, 'error').mockImplementation(() => undefined);
  const told: string[] = [];
  registerDisplay(async (message) => { told.push(message); }, true);
  registerDisplay(async () => { throw new Error('mine'); }, true);
  displayError('oops');
  displayToolCall('look', {});
  await Promise.resolve();
  expect(told).toEqual(['oops', expect.stringContaining('look')]);
  await new Promise(setImmediate);
  expect(log).toHaveBeenCalledWith(expect.stringContaining('[Display]'), expect.any(Error));
});

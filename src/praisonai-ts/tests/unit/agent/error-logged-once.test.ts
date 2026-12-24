/** A failed model call is reported once, however many layers it passes through. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { Logger } from '../../../src/utils/logger';

describe('a failed model call', () => {
  let server: ModelServer;
  let logged: jest.SpyInstance;
  beforeEach(async () => {
    server = await startModelServer(() => ({ status: 400, error: { message: 'bad request' } }));
    logged = jest.spyOn(Logger, 'error').mockResolvedValue(undefined);
  });
  afterEach(async () => {
    jest.restoreAllMocks();
    await server.close();
  });

  const agent = (extra = {}) =>
    new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, ...extra });
  const tools = [{ type: 'function', function: { name: 't', description: 't', parameters: { type: 'object', properties: {} } } }];

  it.each([
    ['plain', { stream: false }],
    ['streaming', { stream: true }],
    ['with tools', { stream: false, tools }],
    ['streaming with tools', { stream: true, tools }],
  ])('is logged once per turn (%s)', async (_name, extra) => {
    const failing = agent(extra);
    await expect(failing.chat('hi')).rejects.toThrow('bad request');
    expect(logged).toHaveBeenCalledTimes(1);
    expect(logged.mock.calls[0][0]).toContain('bad request');
    await expect(failing.chat('hi')).rejects.toThrow('bad request');
    expect(logged).toHaveBeenCalledTimes(2);
  });

  it('is logged once with errorsAsNull', async () => {
    expect(await agent().chat('hi', undefined, undefined, { errorsAsNull: true })).toBeNull();
    expect(logged).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['plain', {}],
    ['with tools', { tools }],
  ])('is not one: nobody reads the stream any more (%s)', async (_name, extra) => {
    server.setScript(() => ({ text: 'one two three four five six', gapMs: 20 }));
    const settled = jest.spyOn(Logger, 'duringRun');
    for await (const _token of agent({ stream: true, ...extra }).stream('hi')) break;
    await expect(settled.mock.results[0].value).rejects.toThrow('cancelled');
    await new Promise((resolve) => setImmediate(resolve));
    expect(logged).not.toHaveBeenCalled();
  });

  it('is logged once when cancelled', async () => {
    server.setScript(() => ({ hang: true }));
    const controller = new AbortController();
    const chat = agent({ stream: true }).chat('hi', undefined, controller.signal);
    await server.waitForRequests(1);
    controller.abort();
    await expect(chat).rejects.toThrow();
    expect(logged).toHaveBeenCalledTimes(1);
  });
});

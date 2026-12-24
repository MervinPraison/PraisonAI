/** A failed model call is reported once, however many layers it passes through. */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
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

  describe('that its signal stopped is not a failure', () => {
    const cancelled = async (extra: object, script: ScriptedReply) => {
      jest.restoreAllMocks();
      const lines: string[] = [];
      for (const stream of ['log', 'warn', 'error'] as const) {
        jest.spyOn(console, stream).mockImplementation((...args: unknown[]) => { lines.push(String(args[0])); });
      }
      jest.spyOn(process.stdout, 'write').mockReturnValue(true); // the answer of a verbose agent
      const controller = new AbortController();
      server.setScript(() => script);
      const asked = server.requests.length;
      const chat = agent(extra).chat('hi', undefined, controller.signal);
      await server.waitForRequests(asked + 1);
      if (script.gapMs) await new Promise((resolve) => setTimeout(resolve, 60));
      controller.abort();
      await expect(chat).rejects.toThrow('cancelled');
      return lines.filter((line) => !line.startsWith('⟳')); // progress of the request
    };
    const midway = { text: 'SECRET words of an answer that never ends', gapMs: 20 };

    it.each([
      ['plain', { stream: false }, { hang: true }],
      ['streaming', { stream: true }, midway],
      ['with tools', { stream: false, tools }, { hang: true }],
      ['streaming with tools', { stream: true, tools }, midway],
    ])('one short line when verbose, none otherwise (%s)', async (_name, extra, script) => {
      expect(await cancelled({ ...extra, verbose: true }, script)).toEqual(['[INFO] The request was cancelled.']);
      expect(await cancelled(extra, script)).toEqual([]);
    });
  });
});

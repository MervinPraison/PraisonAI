import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/index';

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(() => ({ text: 'ok' })); });
afterEach(async () => { await server.close(); jest.restoreAllMocks(); });

describe('a saved chat that cannot be read or saved', () => {
  it.each([true, false])('is always reported (verbose: %s)', async (verbose) => {
    jest.spyOn(console, 'log').mockImplementation(() => undefined);
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const db = { getMessages: async () => { throw new Error('reading failed'); }, saveMessage: async () => { throw new Error('saving failed'); } };
    const agent = new Agent({
      name: 'Ann', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, sessionId: 's', db, verbose,
    } as any);
    expect(await agent.chat('hi')).toBe('ok');
    const said = warn.mock.calls.map((call) => call.join(' '));
    expect(said.filter((line) => /Ann.*could not be read/.test(line) && /reading failed/.test(line)).length).toBeGreaterThan(0);
    expect(said.filter((line) => /Ann.*could not be saved/.test(line) && /saving failed/.test(line))).toHaveLength(2);
  });
});

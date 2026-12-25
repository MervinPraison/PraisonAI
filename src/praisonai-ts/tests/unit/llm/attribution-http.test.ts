/** The ids of an agent reach a gateway as headers, and only when that is asked for. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { forkAgent } from '../../../src/agent/fork';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { resolveBackend } from '../../../src/llm/backend-resolver';
import { ScriptedModel } from '../../../src/testing';
import { resetParityNotices } from '../../../src/utils/parity-notice';

let server: ModelServer;
beforeAll(async () => { server = await startModelServer(() => ({ text: 'hello' })); });
beforeEach(() => { server.requests.length = 0; });
afterAll(() => server.close());

const idsSent = () => server.requests.map(({ headers }) => [headers['x-agent-id'], headers['x-run-id'], headers['x-session-id']]);
const messages = [{ role: 'user' as const, content: 'hi' }];
const models: [string, 'native' | 'ai-sdk', () => string][] = [
  ['openai/gpt-4o-mini', 'native', () => server.url],
  ['anthropic/claude-sonnet-5-5', 'native', () => server.url],
  ['google/gemini-3.8-flash', 'native', () => server.geminiUrl],
  ['anthropic/claude-sonnet-5-5', 'ai-sdk', () => server.url],
];

describe.each(models)('%s (%s)', (llm, backend, url) => {
  const ask = async (attribution?: object) => {
    const { provider, source } = await resolveBackend(llm, { backend, attribution, config: { apiKey: 'k', baseUrl: url() } });
    expect(source).toBe(backend);
    await provider.generateText({ messages });
    for await (const _ of await provider.streamText({ messages })) { /* read it */ }
  };

  it('sends the ids given to resolveBackend, and none without them', async () => {
    await ask({ agentId: 'a', runId: 'r', sessionId: 's' });
    expect(idsSent()).toEqual([['a', 'r', 's'], ['a', 'r', 's']]);
    server.requests.length = 0;
    await ask();
    expect(idsSent()).toEqual([[undefined, undefined, undefined], [undefined, undefined, undefined]]);
  });

  describe('an agent', () => {
    const env = process.env.PRAISONAI_BACKEND;
    beforeEach(() => { process.env.PRAISONAI_BACKEND = backend; });
    afterEach(() => { if (env === undefined) delete process.env.PRAISONAI_BACKEND; else process.env.PRAISONAI_BACKEND = env; });

    it.each([true, false])('sends its ids only with attribution (stream: %s)', async (stream) => {
      const config: SimpleAgentConfig = {
        name: 'Zoë', instructions: 'x', llm, apiKey: 'k', baseURL: url(), runId: 'r', sessionId: 's', autoPersist: false, autoRestore: false, stream, verbose: false,
      };
      await new Agent({ ...config, attribution: true }).chat('hi');
      await new Agent(config).chat('hi');
      expect(idsSent()).toEqual([['Zo%C3%AB', 'r', 's'], [undefined, undefined, undefined]]);
    });

    it('a copy of an agent sends its own ids', async () => {
      const agent = new Agent({ name: 'A', instructions: 'x', llm, apiKey: 'k', baseURL: url(), attribution: true, runId: 'r', sessionId: 's', autoPersist: false, autoRestore: false, stream: false, verbose: false });
      await agent.chat('hi');
      const copy = forkAgent(agent, 'other');
      await copy.chat('hi');
      await agent.chat('hi');
      expect(idsSent()).toEqual([['A', 'r', 's'], ['A', copy.runId, 'other'], ['A', 'r', 's']]);
      expect(server.requests[1].headers.authorization).toBe(server.requests[0].headers.authorization);
    });
  });
});

it('says that a model object with requests of its own does not send them', () => {
  const silent = process.env.PRAISONAI_PARITY_SILENT;
  delete process.env.PRAISONAI_PARITY_SILENT;
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  try {
    resetParityNotices();
    const llm = new ScriptedModel(['hello']);
    new Agent({ instructions: 'x', llm, attribution: true, verbose: false });
    expect(warn.mock.calls).toEqual([[expect.stringMatching(/option "attribution" has no effect here\. This model object makes its own requests/)]]);
  } finally {
    warn.mockRestore();
    if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
  }
});

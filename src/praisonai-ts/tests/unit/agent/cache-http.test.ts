/** `cache: true`, counted in requests that reach a server. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';

let server: ModelServer;
let answers = 0;
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => { answers = 0; server.setScript(() => ({ text: `a${++answers}` })); });

const make = (config: object = {}) =>
  new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, cache: true, ...config } as any);

it('serves start() and chat() the same answers', async () => {
  const agent = make();
  await expect(agent.start('q')).resolves.toBe('a1');
  await expect(agent.chat('q')).resolves.toBe('a1');
  const tokens: string[] = [];
  await expect(agent.start('q', undefined, (token) => tokens.push(token))).resolves.toBe('a1');
  expect(tokens).toEqual(['a1']);
  expect(agent.getResult()).toBe('a1');
  await expect(agent.start('other')).resolves.toBe('a2');
  await expect(make({ cache: false }).start('q')).resolves.toBe('a3');
});

it('asks again when the call has other options', async () => {
  const agent = make();
  await agent.chat('q');
  await expect(agent.chat('q', { seed: 1 })).resolves.toBe('a2');
  await expect(agent.chat('q', { tools: [function lookup() { return 1; }] })).resolves.toBe('a3');
  await expect(agent.chat('q', { seed: 1 })).resolves.toBe('a2');
});

it('does not cache a failure', async () => {
  server.setScript([{ status: 400 }, { text: 'fine' }]);
  const agent = make();
  await expect(agent.start('q')).rejects.toThrow();
  await expect(agent.start('q')).resolves.toBe('fine');
});

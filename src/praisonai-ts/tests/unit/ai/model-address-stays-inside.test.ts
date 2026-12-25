/** The error of a model call names the address that was asked. That is for the developer, not for the visitors of a server. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { createRouteHandler } from '../../../src/ai/nextjs';
import { askTools, callTool } from '../../../src/mcp/published-tools';
import { A2A } from '../../../src/ui/a2a';
import { AGUI } from '../../../src/ui/agui';

let server: ModelServer;
beforeAll(async () => { server = await startModelServer(() => ({ status: 404, error: { message: 'no such model.' } })); });
afterAll(() => server.close());
beforeEach(() => { jest.spyOn(console, 'error').mockImplementation(() => undefined); });
afterEach(() => { jest.restoreAllMocks(); });

const agent = () => new Agent({
  name: 'Inner', instructions: 'i', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, verbose: false, output: 'silent',
});
const post = (body: unknown, headers = {}, path = '') =>
  new Request(`http://app.test/${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) });
const answers: Record<string, () => Promise<string>> = {
  'a route': async () => (await createRouteHandler({ agent: agent() })(post({ message: 'hi' }) as any)).text(),
  'a streaming route': async () => (await createRouteHandler({ agent: agent(), streaming: true })(post({ message: 'hi' }) as any)).text(),
  'AG-UI': async () => (await new AGUI({ agent: agent() }).handle(post({ messages: [{ id: '1', role: 'user', content: 'hi' }] }, {}, 'agui'))).text(),
  'A2A': async () => (await new A2A({ agent: agent() }).handle(post({
    jsonrpc: '2.0', id: 1, method: 'SendMessage', params: { message: { messageId: '1', role: 'ROLE_USER', parts: [{ text: 'hi' }] } },
  }, { 'A2A-Version': '1.0' }, 'a2a'))).text(),
  'an MCP tool': async () => JSON.stringify(await callTool(askTools([agent() as any])[0], { message: 'hi' }, {} as any)),
};

it('is in the error that the program gets', async () => {
  await expect(agent().chat('hi')).rejects.toThrow(server.url);
});

it.each(Object.keys(answers))('is not in what %s answers', async (name) => {
  const text = await answers[name]();
  expect(text).toMatch(/no such model\. Check the model name \\*"gpt-4o-mini\\*"\./);
  expect(text).not.toContain(String(server.port));
});

it.each([
  ['a connection that is refused', () => 'http://127.0.0.1:9/v1/inside', /Connection error\. Check the network\./],
  ['a page in place of an answer', () => server.url, /did not send an answer of a model\./],
] as Array<[string, () => string, RegExp]>)('says nothing of the server after %s', async (_what, address, said) => {
  server.setScript(() => ({ body: { page: 'host inside-7' } }));
  const failing = new Agent({ instructions: 'i', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: address(), stream: false, output: 'silent' });
  const text = await (await createRouteHandler({ agent: failing })(post({ message: 'hi' }) as any)).text();
  expect(text).toMatch(said);
  expect(text).not.toMatch(/127\.0\.0\.1|inside|ECONN/);
}, 30_000);

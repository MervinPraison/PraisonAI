/** The model sees the screen that `computer_screenshot` takes. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { createComputerUse } from '../../../src/integrations/computer-use';

const PNG = 'iVBORw0KGgo=';
let server: ModelServer;
beforeEach(async () => { server = await startModelServer([{ tools: [{ name: 'computer_screenshot', args: {} }] }, { text: 'a login page' }]); });
afterEach(() => server.close());

const computer = (base64: string, approve: () => Promise<boolean> = async () => true) => createComputerUse({
  tools: { screenshot: async () => ({ base64, width: 3, height: 2 }) },
}).onApproval(approve).getTools();
const ask = (tools: Record<string, any>) => new Agent({
  instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, tools: Object.values(tools),
}).chat('what is on the screen?');

it.each([['base64', PNG], ['a data URI', `data:image/png;base64,${PNG}`]])('as a picture, given as %s', async (_, base64) => {
  expect(await ask(computer(base64))).toBe('a login page');
  const [result, shown] = server.requests[1].messages.slice(-2);
  expect(result).toMatchObject({ role: 'tool', content: '{"width":3,"height":2,"hasImage":true}\n[image: image/png]' });
  expect(shown).toMatchObject({ role: 'user', content: [{ type: 'text' }, { type: 'image_url', image_url: { url: `data:image/png;base64,${PNG}` } }] });
});

it('and only the size when there is no picture', async () => {
  await ask(computer(''));
  expect(server.requests[1].messages.slice(-1)).toMatchObject([{ role: 'tool', content: '{"width":3,"height":2,"hasImage":false}' }]);
});

it('but not when the person says no', async () => {
  await ask(computer(PNG, async () => false));
  expect(server.requests[1].rawBody).not.toContain(PNG);
  expect(server.requests[1].messages.slice(-1)[0]).toMatchObject({ role: 'tool', content: expect.stringContaining('denied') });
});

it('any other caller gets the text', async () => {
  expect(await computer(PNG).computer_screenshot.execute({})).toBe('{"width":3,"height":2,"hasImage":true}');
});

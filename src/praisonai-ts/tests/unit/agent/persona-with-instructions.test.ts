/** `role`, `goal` and `backstory` given next to `instructions` are not dropped. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src';

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(() => ({ text: 'ok' })); });
afterEach(() => server.close());

const systemPromptOf = async (config: Record<string, unknown>) => {
  await new Agent({ apiKey: 'test', baseURL: server.url, verbose: false, markdown: false, ...config }).start('go');
  return server.requests[server.requests.length - 1].messages[0].content;
};
const persona = { role: 'Chef', goal: 'Cook', backstory: 'From Rome' };
const written = 'You are a Chef.\nYour goal is: Cook\nBackground: From Rome';

it('sends them after the instructions', async () => {
  expect(await systemPromptOf({ instructions: 'Be kind.', ...persona })).toBe(`Be kind.\n\n${written}`);
});

it('changes nothing for either of them alone', async () => {
  expect(await systemPromptOf({ instructions: 'Be kind.' })).toBe('Be kind.');
  expect(await systemPromptOf(persona)).toBe(written);
});

it('leaves a system template to place them', async () => {
  expect(await systemPromptOf({ instructions: 'Be kind.', ...persona, templates: { system: '{role}: {instructions}' } })).toBe('Chef: Be kind.');
});

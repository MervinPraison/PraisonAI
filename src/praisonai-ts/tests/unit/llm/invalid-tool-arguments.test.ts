/**
 * A model that writes broken tool arguments is told so and can try again. Its
 * own call goes back in the history, where Claude and Gemini accept only an object.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { GoogleProvider } from '../../../src/llm/providers';

let server: ModelServer;
const saved = process.env.PRAISONAI_BACKEND;
beforeEach(async () => { server = await startModelServer(); });
afterEach(async () => {
  if (saved === undefined) delete process.env.PRAISONAI_BACKEND;
  else process.env.PRAISONAI_BACKEND = saved;
  await server.close();
});

const weather = {
  name: 'weather', description: 'Weather', parameters: { type: 'object', properties: { city: { type: 'string' } } },
  execute: async () => 'sunny',
};

describe.each(['native', 'ai-sdk'])('Claude through the %s client', (backend) => {
  it.each([['broken JSON', '{"city": "Par'], ['an array', '["Paris"]']])('goes on after %s', async (_name, args) => {
    process.env.PRAISONAI_BACKEND = backend;
    server.setScript([{ tools: [{ id: 'call_1', name: 'weather', args }] }, { text: 'Sorry, sunny.' }]);
    const agent = new Agent({
      instructions: 'x', llm: 'anthropic/m', apiKey: 'k', verbose: false, tools: [weather],
      baseURL: backend === 'native' ? server.origin : server.url,
    } as any);

    expect(await agent.chat('weather?')).toBe('Sorry, sunny.');
    const [asked, answered] = server.requests[1].messages.slice(-2);
    expect(asked.content).toEqual([expect.objectContaining({ type: 'tool_use', id: 'call_1', input: { INVALID_JSON: args } })]);
    expect(answered.content[0]).toMatchObject({ type: 'tool_result', tool_use_id: 'call_1' });
  });
});

it('sends Gemini an object for a call from another provider', async () => {
  server.setScript([{ text: 'ok' }]);
  await new GoogleProvider('m', { apiKey: 'k', baseUrl: server.geminiUrl }).generateText({
    messages: [
      { role: 'user', content: 'hi' },
      { role: 'assistant', content: null, tool_calls: [
        { id: 'a', type: 'function', function: { name: 'weather', arguments: '{bad' } },
        { id: 'b', type: 'function', function: { name: 'now', arguments: '' } },
      ] },
      { role: 'tool', content: 'Invalid arguments', tool_call_id: 'a', name: 'weather' },
      { role: 'tool', content: '12:00', tool_call_id: 'b', name: 'now' },
    ],
  });
  expect(server.requests[0].messages[1].parts.map((part: any) => part.functionCall.args)).toEqual([{ INVALID_JSON: '{bad' }, {}]);
});

/** Claude refuses earlier tool rounds in a request without tools; `@ai-sdk/anthropic` sends such requests. */
import { startModelServer, type ModelServer } from '../../../helpers/http-model-server';
import { createAISDKBackend } from '../../../../src/llm/providers/ai-sdk';
import type { Message, ToolDefinition } from '../../../../src/llm/providers/types';

const City = { type: 'object', additionalProperties: false, required: ['city'], properties: { city: { type: 'string' } } };
const weather: ToolDefinition = { name: 'weather', description: 'The weather.', parameters: City };
const question: Message = { role: 'user', content: 'How is it in Paris?' };
const talk: Message[] = [
  question,
  { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'weather', arguments: '{"city":"Paris"}' } }] },
  { role: 'tool', name: 'weather', tool_call_id: 'call_1', content: 'Sunny in "tool_use" Paris' },
];

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(() => ({ text: '{"city":"Paris"}' })); });
afterEach(() => server.close());
const claude = () => createAISDKBackend('anthropic/claude-haiku-5-5', { providers: { anthropic: { apiKey: 'test', baseURL: server.url } } });
const named = { tools: [expect.objectContaining({ name: 'weather', input_schema: { type: 'object', properties: {} } })], tool_choice: { type: 'none' } };

it('names the tools of earlier rounds when it asks for an object', async () => {
  const { object } = await claude().generateObject({ messages: talk, schema: City });
  expect(object).toEqual({ city: 'Paris' });
  expect(server.requests[0].body).toMatchObject({ ...named, output_config: { format: { type: 'json_schema' } } });
});

it.each([['without tools', {}], ['when no tool may be called', { tools: [weather], toolChoice: 'none' as const }]])('names them %s', async (_when, more) => {
  await claude().generateText({ messages: talk, ...more });
  for await (const _ of await claude().streamText({ messages: talk, ...more })) { /* read to the end */ }
  expect(server.requests.map(({ body }) => body)).toEqual([expect.objectContaining(named), expect.objectContaining(named)]);
});

it('leaves other requests as they are', async () => {
  await claude().generateText({ messages: talk, tools: [weather] });
  await claude().generateText({ messages: [{ role: 'user', content: 'What is "tool_use"?' }] });
  expect(server.requests[0].body.tools).toEqual([expect.objectContaining({ description: 'The weather.' })]);
  expect(server.requests[0].body.tool_choice).not.toEqual({ type: 'none' });
  expect(server.requests[1].body).not.toHaveProperty('tools');
});

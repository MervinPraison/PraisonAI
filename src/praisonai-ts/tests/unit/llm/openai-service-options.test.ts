/** The options of an `OpenAIService` hold for each of its methods. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { OpenAIService } from '../../../src/llm/openai-service';

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(); });
afterEach(() => server.close());

const messages = [{ role: 'user' as const, content: 'hi' }];
const calls: Array<[string, (service: OpenAIService) => Promise<unknown>]> = [
  ['generateText', (service) => service.generateText('hi')],
  ['generateChat', (service) => service.generateChat(messages)],
  ['streamText', (service) => service.streamText('hi', '', undefined, () => {})],
  ['streamChat', (service) => service.streamChat(messages, undefined, () => {})],
  ['streamChatWithTools', (service) => service.streamChatWithTools(messages)],
  ['chatCompletion', (service) => service.chatCompletion(messages)],
];

it.each(calls)('%s reports its usage and tries as often as it is told', async (_name, call) => {
  jest.spyOn(console, 'error').mockImplementation(() => undefined);
  const used: any[] = [];
  const service = new OpenAIService('gpt-4o-mini', { apiKey: 'k', baseURL: server.url, maxRetries: 0, onUsage: (usage) => used.push(usage) });
  server.setScript([{ text: 'Hi.', usage: { prompt: 7, completion: 3 } }]);
  await call(service);
  expect(used).toMatchObject([{ prompt_tokens: 7, completion_tokens: 3 }]);

  server.requests.length = 0;
  server.setScript(() => ({ status: 503 }));
  await expect(call(service)).rejects.toThrow('503');
  expect(server.requests).toHaveLength(1);
});

it('checks the budget again after a broken structured stream reports usage', async () => {
  const attempts: boolean[] = [];
  const usage = { prompt_tokens: 7, completion_tokens: 3, total_tokens: 10 };
  const fetch: typeof globalThis.fetch = async (_input, init) => {
    const { stream } = JSON.parse(String(init?.body));
    attempts.push(stream === true);
    if (!stream) {
      return Response.json({ choices: [{ index: 0, message: { role: 'assistant', content: '{"n":7}' }, finish_reason: 'stop' }], usage });
    }
    // A stream can report usage before ending without a finish reason.
    const chunk = { choices: [{ index: 0, delta: { content: '{"n":' }, finish_reason: null }], usage };
    return new Response(`data: ${JSON.stringify(chunk)}\n\n`, { headers: { 'content-type': 'text/event-stream' } });
  };
  const onUsage = jest.fn();
  const service = new OpenAIService('gpt-4o-mini', {
    apiKey: 'k', baseURL: server.url, fetch, onUsage,
    beforeRequest: () => {
      if (onUsage.mock.calls.length) throw new Error('Budget spent');
    },
  });

  await expect(service.streamChatWithTools(messages, undefined, undefined, () => {}, undefined, {
    type: 'json_schema', json_schema: { name: 'n', schema: { type: 'object' } },
  })).rejects.toThrow('Budget spent');
  expect(onUsage).toHaveBeenCalledTimes(1);
  expect(onUsage).toHaveBeenCalledWith(usage);
  expect(attempts).toEqual([true]);
});

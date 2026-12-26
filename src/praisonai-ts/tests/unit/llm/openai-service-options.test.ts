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

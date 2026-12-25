import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { OpenAIService } from '../../../src/llm/openai';

let server: ModelServer;
const savedBase = process.env.OPENAI_BASE_URL;
beforeAll(async () => {
  server = await startModelServer((request) => ({ text: request.stream ? 'Mock stream response' : 'Mock response' }));
  process.env.OPENAI_BASE_URL = server.url;
});
afterAll(async () => {
  if (savedBase === undefined) delete process.env.OPENAI_BASE_URL;
  else process.env.OPENAI_BASE_URL = savedBase;
  await server.close();
});

describe('OpenAIService', () => {
  let openAIService: OpenAIService;

  beforeEach(() => {
    openAIService = new OpenAIService();
  });

  describe('text generation', () => {
    it('should generate text with default settings', async () => {
      const prompt = 'Hello, how are you?';
      const response = await openAIService.generateText(prompt);
      expect(response).toBe('Mock response');
    });

    it('should generate chat response', async () => {
      const messages = [
        { role: 'user' as const, content: 'Hello' }
      ];
      const response = await openAIService.generateChat(messages);
      expect(response.content).toBe('Mock response');
      expect(response.role).toBe('assistant');
    });

    it('should handle errors gracefully', async () => {
      const mockError = new Error('API Error');
      jest.spyOn(openAIService as any, 'getClient').mockRejectedValue(mockError);

      await expect(openAIService.generateText('test')).rejects.toThrow('API Error');
    });
  });

  describe('default model', () => {
    const fakeClient = () => {
      const create = jest.fn().mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: 'ok' } }],
      });
      return { create, client: { chat: { completions: { create } } } };
    };

    it('defaults to gpt-6-luna (gpt-5-nano shuts down 2026-12-11)', async () => {
      const { create, client } = fakeClient();
      jest.spyOn(openAIService as any, 'getClient').mockResolvedValue(client);

      await openAIService.generateText('hi');

      expect(create.mock.calls[0][0].model).toBe('gpt-6-luna');
      expect(create.mock.calls[0][0]).not.toHaveProperty('temperature');
    });

    it('still sends an explicit non-default temperature', async () => {
      const { create, client } = fakeClient();
      jest.spyOn(openAIService as any, 'getClient').mockResolvedValue(client);

      await openAIService.generateText('hi', '', 0.2);

      expect(create.mock.calls[0][0]).toMatchObject({
        temperature: 0.2,
        reasoning_effort: 'none',
      });
    });

    it('keeps Chat Completions function calling available on Luna', async () => {
      const { create, client } = fakeClient();
      jest.spyOn(openAIService as any, 'getClient').mockResolvedValue(client);

      await openAIService.generateChat(
        [{ role: 'user', content: 'Say hello' }],
        undefined,
        [{ type: 'function', function: { name: 'say_hello' } }],
      );

      expect(create.mock.calls[0][0]).toMatchObject({
        model: 'gpt-6-luna',
        reasoning_effort: 'none',
        tools: [{ type: 'function', function: { name: 'say_hello' } }],
      });
      expect(create.mock.calls[0][0]).not.toHaveProperty('temperature');
    });

    it('omits custom temperature on non-Luna reasoning models (o3-mini, gpt-5)', async () => {
      for (const model of ['o3-mini', 'gpt-5']) {
        const { create, client } = fakeClient();
        const svc = new OpenAIService(model);
        jest.spyOn(svc as any, 'getClient').mockResolvedValue(client);

        await svc.generateText('hi', '', 0.2);

        expect(create.mock.calls[0][0].model).toBe(model);
        expect(create.mock.calls[0][0]).not.toHaveProperty('temperature');
        expect(create.mock.calls[0][0]).not.toHaveProperty('reasoning_effort');
      }
    });

    it('matches provider-prefixed openai/gpt-6-luna models', async () => {
      const { create, client } = fakeClient();
      const prefixed = new OpenAIService('openai/gpt-6-luna');
      jest.spyOn(prefixed as any, 'getClient').mockResolvedValue(client);

      await prefixed.generateText('hi');
      expect(create.mock.calls[0][0].model).toBe('openai/gpt-6-luna');
      expect(create.mock.calls[0][0]).not.toHaveProperty('temperature');
      expect(create.mock.calls[0][0]).not.toHaveProperty('reasoning_effort');

      await prefixed.generateChat(
        [{ role: 'user', content: 'Use tool' }],
        undefined,
        [{ type: 'function', function: { name: 'lookup' } }],
      );
      expect(create.mock.calls[1][0]).toMatchObject({
        model: 'openai/gpt-6-luna',
        reasoning_effort: 'none',
      });
      expect(create.mock.calls[1][0]).not.toHaveProperty('temperature');
    });
  });
});

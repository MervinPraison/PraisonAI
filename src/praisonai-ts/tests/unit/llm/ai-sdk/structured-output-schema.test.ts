/**
 * Structured output with the real `ai` package: a plain JSON Schema (what
 * `outputSchema`, a task's `outputJson` and the reflection step pass) and a zod
 * schema must both reach the model.
 */

import { z } from 'zod';
import { AISDKBackend } from '../../../../src/llm/providers/ai-sdk/backend';
import { Agent } from '../../../../src/agent/simple';
import { responseFormat } from '../../../../src/agent/loop/model-port';

const plain = { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] };

function backendWith(sent: any[]) {
  const backend = new AISDKBackend('anthropic/claude-haiku-4-5');
  (backend as any).model = {
    specificationVersion: 'v3',
    provider: 'test',
    modelId: 'test',
    supportedUrls: {},
    doGenerate: async (options: any) => {
      sent.push(options.responseFormat);
      return {
        content: [{ type: 'text', text: '{"city":"Paris"}' }],
        finishReason: { unified: 'stop', raw: 'stop' },
        usage: { inputTokens: { total: 1 }, outputTokens: { total: 1 } },
        warnings: [],
      };
    },
  };
  return backend;
}

describe('structured output schemas', () => {
  it.each([['a plain JSON Schema', plain], ['a zod schema', z.object({ city: z.string() })]])(
    'reaches an AI SDK model as %s', async (_name, schema) => {
      const sent: any[] = [];
      const result = await backendWith(sent).generateObject({
        messages: [{ role: 'user', content: 'Where?' }], schema: schema as any,
      });
      expect(result.object).toEqual({ city: 'Paris' });
      expect(sent[0]).toMatchObject({ type: 'json', schema: plain });
    });

  it('sends JSON Schema to OpenAI when outputSchema is a zod schema', () => {
    const agent = new Agent({ instructions: 'x', apiKey: 'k', outputSchema: z.object({ city: z.string() }) as any });
    expect(responseFormat((agent as any).outputSchema, 'answer')).toMatchObject({ json_schema: { schema: plain } });
  });

  it('asks for the object after the tool results, not after an answer of its own', async () => {
    const agent = new Agent({
      instructions: 'x', llm: 'anthropic/claude-haiku-4-5', verbose: false, outputSchema: plain, stream: false,
      tools: [function weather(city: string) { return `sunny in ${city}`; }],
    });
    const answers = [
      { text: '', toolCalls: [{ id: 'c1', type: 'function', function: { name: 'weather', arguments: '{"city":"Paris"}' } }] },
      { text: 'It is sunny.' },
    ];
    const generateObject = jest.fn(async (_options: any) => ({ object: { city: 'Paris' } }));
    jest.spyOn(agent as any, 'getBackend').mockResolvedValue({
      generateText: async () => answers.shift(), generateObject,
    });

    expect(await agent.start('Weather?')).toBe('{"city":"Paris"}');
    const roles = generateObject.mock.calls[0][0].messages.map((message: any) => message.role);
    // Claude refuses a structured request that ends with an assistant message.
    expect(roles).toEqual(['system', 'user', 'assistant', 'tool']);
  });
});

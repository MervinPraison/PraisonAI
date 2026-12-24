/**
 * Structured output with the real `ai` package: a plain JSON Schema (what
 * `outputSchema`, a task's `outputJson` and the reflection step pass) and a zod
 * schema must both reach the model.
 */

import { z } from 'zod';
import { AISDKBackend } from '../../../../src/llm/providers/ai-sdk/backend';
import { Agent } from '../../../../src/agent/simple';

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
    expect((agent as any).getResponseFormat().json_schema.schema).toMatchObject(plain);
  });
});

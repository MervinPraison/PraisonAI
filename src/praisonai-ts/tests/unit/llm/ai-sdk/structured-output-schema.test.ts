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

function backendWith(sent: any[], text = '{"city":"Paris"}', reason = 'stop') {
  const backend = new AISDKBackend('anthropic/claude-haiku-4-5');
  (backend as any).model = {
    specificationVersion: 'v3',
    provider: 'test',
    modelId: 'test',
    supportedUrls: {},
    doGenerate: async (options: any) => {
      sent.push({ ...options.responseFormat, system: options.prompt.filter((m: any) => m.role === 'system').map((m: any) => m.content).join('|') });
      return {
        content: [{ type: 'text', text }],
        finishReason: { unified: reason, raw: reason },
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

  describe('that Claude cannot take', () => {
    const messages = [{ role: 'system' as const, content: 'Be brief.' }, { role: 'user' as const, content: 'Go' }];
    const scores = z.object({ scores: z.record(z.number()) });
    type Tree = { name: string; parts: Tree[] };
    const tree: z.ZodType<Tree> = z.lazy(() => z.object({ name: z.string(), parts: z.array(tree) }));

    it.each<[string, any, object, string]>([
      ['a map', scores, { scores: { ann: 3 } }, '"additionalProperties":{"type":"number"}'],
      ['a tree', z.object({ root: tree }), { root: { name: 'a', parts: [{ name: 'b', parts: [] }] } }, '"$ref"'],
    ])('goes into the instructions: %s', async (_name, schema, answer, inSchema) => {
      const sent: any[] = [];
      const { object, usage } = await backendWith(sent, `\`\`\`json\n${JSON.stringify(answer)}\n\`\`\``).generateObject({ messages, schema });
      expect(object).toEqual(answer);
      expect(usage.totalTokens).toBe(2);
      expect(sent).toHaveLength(1);
      expect(sent[0].system).toMatch(/^Be brief\.\n\nRespond only with JSON that matches this schema:/);
      expect(sent[0].system).toContain(inSchema);
      expect(sent[0].schema).toBeUndefined();
    });

    it.each([
      ['{"scores":{"ann":"three"}}', 'stop', 'INVALID_OUTPUT'],
      ['I would rather not.', 'stop', 'INVALID_OUTPUT'],
      ['{"scores":{"ann"', 'length', 'TOKEN_LIMIT'],
      ['', 'content-filter', 'REFUSED'],
    ])('fails as other answers do: %s', async (text, reason, code) => {
      const error: any = await backendWith([], text, reason).generateObject({ messages, schema: scores as any, maxRetries: 0 }).catch((e) => e);
      expect(error).toMatchObject({ code, modelName: 'claude-haiku-4-5' });
      expect(error.usage.totalTokens).toBe(2);
    });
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

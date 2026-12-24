/** Tools reach Gemini in the field that takes JSON Schema. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { GoogleProvider } from '../../../src/llm/providers/google';

describe('GoogleProvider tool schemas', () => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer(() => ({ text: 'ok' })); });
  afterEach(() => server.close());

  const send = async (parameters: any, stream = false) => {
    const provider = new GoogleProvider('gemini-x', { apiKey: 'dummy', baseUrl: server.geminiUrl });
    const request = { messages: [{ role: 'user' as const, content: 'hi' }], tools: [{ name: 'save', parameters }] };
    if (stream) for await (const _ of await provider.streamText(request)) { /* drain */ }
    else await provider.generateText(request);
    return server.requests[0].body.tools[0].functionDeclarations[0];
  };

  it.each([false, true])('sends JSON Schema unchanged (stream: %s)', async (stream) => {
    const schema = {
      type: 'object',
      properties: { tags: { type: 'object', additionalProperties: { type: 'string' } }, node: { $ref: '#/$defs/node' } },
      $defs: { node: { type: 'object', properties: { next: { $ref: '#/$defs/node' } } } },
    };
    const sent = await send(schema, stream);
    expect(sent.parametersJsonSchema).toEqual(schema);
    expect(sent).not.toHaveProperty('parameters');
  });

  it('sends an empty object schema for a tool without parameters', async () => {
    expect((await send(undefined)).parametersJsonSchema).toEqual({ type: 'object', properties: {} });
  });

  it("keeps Gemini's own schema format in its own field", async () => {
    const schema = { type: 'OBJECT', properties: { city: { type: 'STRING' } } };
    const sent = await send(schema);
    expect(sent.parameters).toEqual(schema);
    expect(sent).not.toHaveProperty('parametersJsonSchema');
  });
});

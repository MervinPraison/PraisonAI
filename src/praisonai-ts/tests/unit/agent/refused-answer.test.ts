/** A refused question must never come back as an empty answer. */
import '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { OpenAIProvider } from '../../../src/llm/providers/openai';

const saved = { ...process.env };
let message: Record<string, unknown>;
let finish: string;
beforeEach(() => {
  delete process.env.OPENAI_BASE_URL;
  Object.assign(process.env, { OPENAI_API_KEY: 'k', ANTHROPIC_API_KEY: 'k', GOOGLE_API_KEY: 'k' });
  jest.spyOn(console, 'error').mockImplementation(() => {});
  jest.spyOn(globalThis, 'fetch').mockImplementation(async (url: any, init: any) => {
    const { stream } = JSON.parse(init.body);
    const answer = String(url).includes('anthropic') ? { content: [], stop_reason: 'refusal', usage: {} }
      : String(url).includes('google') ? { promptFeedback: { blockReason: 'PROHIBITED_CONTENT' } }
        : { choices: [{ index: 0, [stream ? 'delta' : 'message']: message, finish_reason: finish }] };
    return new Response(stream ? `data: ${JSON.stringify(answer)}\n\ndata: [DONE]\n\n` : JSON.stringify(answer), {
      headers: { 'content-type': stream ? 'text/event-stream' : 'application/json' },
    });
  });
});
afterEach(() => { process.env = { ...saved }; jest.restoreAllMocks(); });

const ask = (llm: string, stream: boolean) => new Agent({ instructions: 'x', verbose: false, llm, stream }).chat('hi');

it.each([true, false])('returns what an OpenAI model says when it refuses (stream: %s)', async (stream) => {
  message = { role: 'assistant', content: null, refusal: 'I cannot help with that.' };
  finish = 'stop';
  expect(await ask('gpt-6-luna', stream)).toBe('I cannot help with that.');
});

it('says so when a filter withheld the answer', async () => {
  message = { role: 'assistant', content: null };
  finish = 'content_filter';
  for (const [llm, stream] of [['gpt-6-luna', true], ['gpt-6-luna', false], ['claude-opus-5-5', false], ['google/gemini-3.8-flash', false]] as const) {
    await expect(ask(llm, stream)).rejects.toMatchObject({ code: 'REFUSED', message: expect.stringContaining('refused') });
  }
});

it('an OpenAI refusal in words is no answer to a schema', async () => {
  message = { role: 'assistant', content: null, refusal: 'I cannot help with that.' };
  finish = 'stop';
  const asked = new Agent({ instructions: 'x', verbose: false, llm: 'gpt-6-luna' }).chat('hi', { output: { type: 'object' } });
  await expect(asked).rejects.toMatchObject({ code: 'REFUSED', partialText: 'I cannot help with that.' });
});

it('a refusal is not an empty object', async () => {
  message = { role: 'assistant', content: null, refusal: 'No.' };
  finish = 'stop';
  const asked = new OpenAIProvider('gpt-6-luna').generateObject({ messages: [{ role: 'user', content: 'hi' }], schema: { type: 'object' } });
  await expect(asked).rejects.toMatchObject({ code: 'REFUSED', partialText: 'No.' });
});

/** `praisonai/ai` finds Google's key under the names that an Agent and the docs use. */
import '../../helpers/http-model-server';
import { embed } from '../../../src/ai/embed';
import { generateText } from '../../../src/ai/generate-text';
import { transcribe } from '../../../src/ai/speech';

const saved = { ...process.env };
let keys: Array<string | null>;
beforeEach(() => {
  keys = [];
  for (const name of ['GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY']) delete process.env[name];
  jest.spyOn(globalThis, 'fetch').mockImplementation(async (_input: any, init: any) => {
    keys.push(new Headers(init.headers).get('x-goog-api-key'));
    return new Response(JSON.stringify({
      embedding: { values: [1] }, candidates: [{ content: { parts: [{ text: 'hi' }] }, finishReason: 'STOP' }],
    }), { headers: { 'content-type': 'application/json' } });
  });
});
afterEach(() => { process.env = { ...saved }; jest.restoreAllMocks(); });

it.each(['GOOGLE_API_KEY', 'GEMINI_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY'])('%s', async (name) => {
  process.env[name] = 'mine';
  await generateText({ model: 'google/gemini-3.8-flash', prompt: 'hi' });
  await embed({ model: 'google/gemini-embedding-2', value: 'hi' });
  await transcribe({ model: 'google/gemini-3.8-flash', audio: Buffer.from('RIFF') }).catch((error) => {
    // Older packages cannot transcribe, but none may miss the key.
    expect(String(error)).not.toMatch(/key is missing/i);
  });
  expect(keys.length).toBeGreaterThanOrEqual(2);
  expect(new Set(keys)).toEqual(new Set(['mine']));
});

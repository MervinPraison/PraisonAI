/**
 * `embed --provider` picks the provider that gets the text, not only the name
 * of the default model. Fetch is replaced, so nothing leaves the machine.
 */
jest.unmock('openai');
// The OpenAI client sends with node-fetch, the AI SDK with the global fetch.
jest.mock('node-fetch', () => ({
  __esModule: true,
  ...jest.requireActual('node-fetch'),
  default: (url: string, init: RequestInit) => globalThis.fetch(url, init),
}));

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execute, type EmbedOptions } from '../../../src/cli/commands/embed';
import * as llm from '../../../src/llm/backend-resolver';
import { embed } from '../../../src/llm/embeddings';

const OPENAI = 'api.openai.com';
const GOOGLE = 'generativelanguage.googleapis.com';

describe('embed --provider', () => {
  const saved = { ...process.env };
  const realFetch = globalThis.fetch;
  let dir: string;
  let sent: string[];
  let printed: string;

  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'embed-cli-'));
    fs.writeFileSync(path.join(dir, 'doc.txt'), 'hello');
    fs.writeFileSync(path.join(dir, 'data.json'), JSON.stringify({ texts: ['a'], embeddings: [[1, 2]] }));
    Object.assign(process.env, { OPENAI_API_KEY: 'sk-dummy', GOOGLE_GENERATIVE_AI_API_KEY: 'g-dummy' });
    delete process.env.OPENAI_BASE_URL;
    delete process.env.PRAISONAI_BACKEND;
    sent = [];
    printed = '';
    globalThis.fetch = fakeFetch;
    jest.spyOn(console, 'log').mockImplementation((text) => { printed += text; });
    jest.spyOn(process, 'exit').mockImplementation((code) => { throw new Error(`exit ${code}`); });
  });
  afterEach(() => {
    jest.restoreAllMocks();
    globalThis.fetch = realFetch;
    process.env = { ...saved };
    fs.rmSync(dir, { recursive: true, force: true });
  });

  const fakeFetch = (async (input: any, init: any) => {
    const url = new URL(String(input.url ?? input));
    const body = JSON.parse(init.body);
    const model = /models\/([^:]+)/.exec(url.pathname)?.[1] ?? body.model;
    sent.push(`${url.host} ${model}`);
    const answer = url.host === GOOGLE
      ? (body.requests ? { embeddings: body.requests.map(() => ({ values: [1, 2] })) } : { embedding: { values: [1, 2] } })
      : { model, data: [body.input].flat().map((_: string, index: number) => ({ index, embedding: [1, 2] })), usage: { prompt_tokens: 1, total_tokens: 1 } };
    return new Response(JSON.stringify(answer), { headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;

  const run = async (args: string[], options: EmbedOptions) => {
    printed = '';
    await execute(args, { json: true, ...options });
    return JSON.parse(printed);
  };
  const file = (name: string) => path.join(dir, name);

  describe.each<[string, () => string[], () => EmbedOptions]>([
    ['text', () => ['text', 'hello'], () => ({})],
    ['text (several)', () => ['text', 'hello', 'you'], () => ({})],
    ['file', () => ['file', file('doc.txt')], () => ({})],
    ['query', () => ['query', 'hello'], () => ({ file: file('data.json') })],
  ])('%s', (_name, args, extra) => {
    it.each<[EmbedOptions, string]>([
      [{}, `${OPENAI} text-embedding-3-small`],
      [{ provider: 'openai' }, `${OPENAI} text-embedding-3-small`],
      [{ provider: 'mistral' }, `${OPENAI} text-embedding-3-small`],
      [{ provider: 'google' }, `${GOOGLE} gemini-embedding-2`],
      [{ provider: 'gemini' }, `${GOOGLE} gemini-embedding-2`],
      [{ provider: 'google', model: 'gemini-embedding-001' }, `${GOOGLE} gemini-embedding-001`],
      [{ provider: 'google', model: 'openai/text-embedding-3-large' }, `${OPENAI} text-embedding-3-large`],
    ])('%j goes to %s', async (options, target) => {
      expect((await run(args(), { ...extra(), ...options })).success).toBe(true);
      expect(sent).toEqual([target]);
    });

    it.each([
      ['google', /@ai-sdk\/google/],
      ['cohere', /@ai-sdk\/cohere/],
    ])('%s without the ai package is an error, not a request to OpenAI', async (provider, hint) => {
      jest.spyOn(llm, 'isAISDKAvailable').mockResolvedValue(false);
      await expect(run(args(), { ...extra(), provider })).rejects.toThrow('exit 1');
      expect(printed).toMatch(hint);
      expect(sent).toEqual([]);
    });
  });

  it('prints the same model name for OpenAI as before', async () => {
    expect((await run(['text', 'hello'], { provider: 'openai' })).meta.model).toBe('text-embedding-3-small');
  });

  it('a query goes where the vectors of its file came from', async () => {
    await run(['text', 'hello'], { provider: 'google', save: file('google.json') });
    await run(['text', 'hello'], { save: file('openai.json') });
    sent = [];
    await run(['query', 'hello'], { file: file('google.json') });
    await run(['query', 'hello'], { file: file('openai.json'), provider: 'gemini' });
    expect(sent).toEqual([`${GOOGLE} gemini-embedding-2`, `${OPENAI} text-embedding-3-small`]);
  });

  it('a gateway in OPENAI_BASE_URL still gets other vendors\' models without the ai package', async () => {
    process.env.OPENAI_BASE_URL = 'http://gateway.test/v1';
    await embed('hello', { model: 'google/text-embedding-004', backend: 'native' });
    expect(sent).toEqual(['gateway.test text-embedding-004']);
  });
});

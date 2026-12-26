/**
 * `praisonai/anthropic`, `/google`, `/openai` and `/openai-compatible`: a model
 * by static import, for programs that hold only the provider they use.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import path from 'node:path';
import { build } from 'esbuild';
import { Agent } from '../../../src/agent/simple';
import { anthropic } from '../../../src/anthropic';
import { google } from '../../../src/google';
import { openai } from '../../../src/openai';
import { openaiCompatible } from '../../../src/openai-compatible';

let server: ModelServer;
const savedEnv = process.env;
beforeAll(async () => { server = await startModelServer(); });
beforeEach(() => {
  process.env = Object.fromEntries(Object.entries(savedEnv).filter(([name]) => !/^(PRAISONAI|OPENAI|GOOGLE|GEMINI|ANTHROPIC)_/.test(name)));
  server.requests.length = 0;
});
afterAll(async () => {
  process.env = savedEnv;
  await server.close();
});

const MODELS = [
  ['anthropic', () => anthropic('claude-3-5-sonnet-latest', { apiKey: 'k', baseURL: server.url, maxTokens: 77 }), '/v1/messages'],
  ['google', () => google('gemini-3.8-flash', { apiKey: 'k', baseURL: server.geminiUrl, maxTokens: 77 }), '/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse'],
  ['openai', () => openai('gpt-4o-mini', { apiKey: 'k', baseURL: server.url, maxTokens: 77 }), '/v1/chat/completions'],
  ['openai-compatible', () => openaiCompatible('my-model', { baseURL: server.url, maxTokens: 77 }), '/v1/chat/completions'],
] as const;

it.each(MODELS)('%s runs an agent with tools', async (id, model, path) => {
  server.setScript([{ tools: [{ name: 'weather', args: { city: 'Paris' } }] }, { text: 'It is sunny.' }]);
  const agent = new Agent({ instructions: 'x', verbose: false, llm: model(), tools: [function weather(city: string) { return `sunny in ${city}`; }] });
  await expect(agent.chat('Weather?')).resolves.toBe('It is sunny.');
  expect(server.requests.map((request) => request.path)).toEqual([path, path]);
  expect(JSON.stringify(server.requests[1].messages)).toContain('sunny in Paris');
  const { body } = server.requests[0];
  expect(body.max_tokens ?? body.generationConfig.maxOutputTokens).toBe(77);
  expect(model().providerId).toBe(id);
});

it.each(MODELS)('%s: `retry` of the agent counts the tries', async (_id, model) => {
  server.setScript(() => ({ status: 503 }));
  const agent = new Agent({
    instructions: 'x', verbose: false, llm: model(), retry: { maxRetries: 1, baseDelay: 0.001, maxDelay: 0.001 },
  });
  await expect(agent.chat('hi')).rejects.toThrow();
  expect(server.requests).toHaveLength(2);
});

it('takes another name, and never sends OPENAI_API_KEY to another server', async () => {
  process.env.OPENAI_API_KEY = 'openai-secret';
  server.setScript(() => ({ text: 'ok' }));
  const messages = [{ role: 'user' as const, content: 'hi' }];
  const model = openaiCompatible('m', { baseURL: server.url, name: 'my-gateway' });
  expect(model.providerId).toBe('my-gateway');
  await model.generateText({ messages });
  await openaiCompatible('m', { baseURL: server.url, apiKey: 'mine' }).generateText({ messages });
  expect(server.requests.map(({ headers }) => headers.authorization)).toEqual(['Bearer not-needed', 'Bearer mine']);
  expect(() => openaiCompatible('m', {} as any)).toThrow(/baseURL/);
});

it.each(['anthropic', 'google', 'openai', 'openai-compatible'])('a bundle with praisonai/%s holds no other provider', async (entry) => {
  const { metafile } = await build({
    entryPoints: [path.resolve(__dirname, `../../../src/${entry}.ts`)],
    bundle: true, write: false, metafile: true, platform: 'node', format: 'esm', packages: 'external', outdir: 'unused',
    tsconfigRaw: {}, // its `paths` would bundle the packages
  });
  const files = Object.keys(metafile.inputs).map((file) => file.replace(/^.*src\//, ''));
  // Loaded on start: of the `openai` package only its error classes. The logger's optional terminal packages are dynamic imports.
  const packages = [...new Set(Object.values(metafile.outputs).flatMap((output) => output.imports)
    .filter((each) => each.kind === 'import-statement').map((each) => each.path))];
  const own = entry.startsWith('openai') ? 'openai' : entry;
  expect(files.filter((file) => /^llm\/providers\/(anthropic|google|openai|index|registry|ai-sdk\/.*)\.ts$/.test(file)))
    .toEqual([`llm/providers/${own}.ts`]);
  expect(packages).toEqual(own === 'openai' ? ['openai/core/error'] : []);
});

it('praisonai/core needs only the error classes of the `openai` package, now or later', async () => {
  const { metafile } = await build({
    entryPoints: [path.resolve(__dirname, '../../../src/core.ts')],
    bundle: true, write: false, metafile: true, treeShaking: true, platform: 'node', format: 'esm', packages: 'external', outdir: 'unused',
    tsconfigRaw: {},
  });
  const imported = new Set(Object.values(metafile.outputs).flatMap((output) => output.imports).map((each) => each.path));
  expect([...imported].filter((name) => name.startsWith('openai'))).toEqual(['openai/core/error']);
});

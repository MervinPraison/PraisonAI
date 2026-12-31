/** `benchmark --real` measures answers, not failures, with the client that `--backend` names. */
import { startModelServer, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';
import { quickBackOff } from '../../helpers/quick-back-off';
import { runCli } from '../../helpers/run-cli';

const saved = { ...process.env };
let server: ModelServer;
beforeEach(async () => {
  server = await startModelServer(reply);
  process.env = { PATH: saved.PATH, HOME: saved.HOME, OPENAI_API_KEY: 'sk-dummy', OPENAI_BASE_URL: server.url };
});
afterEach(async () => {
  jest.restoreAllMocks();
  process.env = { ...saved };
  await server.close();
});

const reply = ({ path, body }: RecordedRequest) => {
  if (path.endsWith('/embeddings')) {
    return { body: { model: body.model, data: body.input.map((_: string, index: number) => ({ index, embedding: [1, 2] })), usage: { prompt_tokens: 1, total_tokens: 1 } } };
  }
  if (path.endsWith('/responses')) {
    return { body: {
      id: 'r', object: 'response', created_at: 1, model: body.model, status: 'completed',
      output: [{ type: 'message', id: 'm', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'OK', annotations: [] }] }],
      usage: { input_tokens: 1, output_tokens: 1 },
    } };
  }
  return { text: 'OK' };
};

it.each(['latency', 'streaming', 'embedding'])('%s fails when the server does not answer', async (what) => {
  await server.close();
  quickBackOff();
  const { code, out, err } = await runCli('benchmark', what, '--real', '--iterations', '1');
  expect(code).toBeGreaterThan(0);
  expect(out).not.toContain('Benchmark Results');
  expect(err).toMatch(/^Error: ./m);
});

it.each(['latency', 'streaming', 'embedding'])('%s measures answers', async (what) => {
  const { code, json } = await runCli('benchmark', what, '--real', '--iterations', '2', '--json');
  expect([code, json.data.result.iterations]).toEqual([0, 2]);
  expect(server.requests).toHaveLength(2);
});

it.each([
  ['latency', 'native', ['openai/js']], ['latency', 'both', ['openai/js', 'ai-sdk']], ['embedding', 'both', ['openai/js', 'ai-sdk']],
])('%s --backend %s', async (what, backend, clients) => {
  jest.spyOn(console, 'warn').mockImplementation();
  const { code, json } = await runCli('benchmark', what, '--real', '--iterations', '1', '--backend', backend, '--json');
  expect(code).toBe(0);
  expect((json.data.results ?? [json.data.result]).map(({ name }: { name: string }) => name.split(' ').pop())).toEqual(backend === 'both' ? ['native', 'ai-sdk'] : [backend]);
  expect(server.requests.map(({ headers }) => /ai-sdk/.exec(String(headers['user-agent']))?.[0] ?? 'openai/js')).toEqual(clients);
});

it('refuses an unknown backend', async () => {
  const { code, json } = await runCli('benchmark', 'latency', '--backend', 'nosuch', '--json');
  expect([code, json.success]).toEqual([2, false]);
});

it('run --real does not ask for --real, and the unit stands apart from the number', async () => {
  const entry = require.resolve('../../../package.json');
  jest.doMock('../../../src/utils/node-require', () => ({ nodeRequire: () => ({ resolve: () => entry }) }));
  try {
    const real = await runCli('benchmark', 'run', '--real', '--iterations', '1');
    expect(real).toMatchObject({ code: 0, out: expect.stringContaining('First-Call Latency (Real)') });
    expect(real.out).not.toContain('--real');
    expect((await runCli('benchmark', 'run', '--iterations', '1')).out).toContain('Use --real');
  } finally {
    jest.dontMock('../../../src/utils/node-require');
  }
  expect((await runCli('benchmark', 'embedding', '--real', '--iterations', '1')).out).toMatch(/\d +vectors\/sec/);
});

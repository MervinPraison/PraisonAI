import fs from 'fs';
import os from 'os';
import path from 'path';
import { startService } from '../../helpers/reroute-fetch';
import { runCli } from '../../helpers/run-cli';

const saved = { ...process.env };
let home: string;
beforeEach(() => {
  home = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-cli-'));
  process.env.PRAISONAI_HOME = home;
});
afterEach(() => {
  process.env = { ...saved };
  fs.rmSync(home, { recursive: true, force: true });
});

it('every tool that `tools list` shows works with --tools and `tools info`', async () => {
  const { builtinTools } = (await runCli('tools', 'list', '--json')).json.data;
  const { loadTools } = await import('../../../src/cli/runtime/tools');
  const ids = builtinTools.map(({ id }: any) => id);
  expect(ids).toEqual(expect.arrayContaining(['tavily', 'firecrawl-scrape', 'valyu-web', 'superagent-redact', 'bedrock-browser-click']));
  expect(await loadTools(ids.join(','))).toHaveLength(ids.length);
  expect((await runCli('tools', 'info', 'valyu-web', '--json')).json.data.tool).toMatchObject({ id: 'valyu-web', packageName: '@valyu/ai-sdk' });
});

it('the name of a service leads to its tools', async () => {
  const { loadTools } = await import('../../../src/cli/runtime/tools');
  await expect(loadTools('firecrawl')).rejects.toThrow('Name one of them: firecrawl-scrape, firecrawl-crawl');
  expect((await runCli('tools', 'info', 'crw', '--json')).json.data.tool.tools).toEqual(['crw-scrape', 'crw-crawl']);
  expect((await runCli('tools', 'test', 'crw')).err).toContain('crw-scrape, crw-crawl');
});

it('no package is asked for where none is needed', async () => {
  const { tools } = (await runCli('tools', 'doctor', '--json')).json.data;
  const installed = Object.fromEntries(tools.map(({ id, installed }: any) => [id, installed]));
  expect(installed).toMatchObject({ tavily: true, perplexity: true, parallel: true, airweave: true, valyu: false });
  const { out } = await runCli('tools', 'info', 'tavily');
  expect(out).toContain('none needed');
  expect(out).not.toContain('npm install');
});

it('the examples call what an Agent has', async () => {
  const { Agent } = await import('../../../src');
  for (const id of ['code-execution', 'tavily', 'exa', 'superagent', 'valyu']) {
    const { example } = (await runCli('tools', 'example', id, '--json')).json.data;
    expect(example).not.toContain('verify('); // the newest package has none
    const [, method] = /console\.log\(await agent\.(\w+)\('.*'\)\);/.exec(example)!;
    expect(typeof (Agent.prototype as any)[method]).toBe('function');
  }
});

it('test and doctor say which package or login is missing', async () => {
  for (const name of ['VERCEL_OIDC_TOKEN', 'VERCEL_TOKEN', 'VERCEL_TEAM_ID', 'VERCEL_PROJECT_ID']) delete process.env[name];
  Object.assign(process.env, { VALYU_API_KEY: 'k', FIRECRAWL_API_KEY: 'k' });
  const test = async (id: string) => (await runCli('tools', 'test', id, '--json')).json.data;
  const login = 'VERCEL_OIDC_TOKEN or VERCEL_TOKEN + VERCEL_TEAM_ID + VERCEL_PROJECT_ID';

  expect(await test('valyu-web')).toMatchObject({ message: expect.stringContaining('Missing package'), missingEnv: [], install: 'npm install @valyu/ai-sdk' });

  expect(await test('code-execution')).toMatchObject({ missingEnv: [login] });
  const { tools } = (await runCli('tools', 'doctor', '--json')).json.data;
  expect(tools.find(({ id }: any) => id === 'code-execution').missingEnv).toEqual([login]);
  expect((await runCli('tools', 'info', 'code-execution')).out).toContain(login);
  Object.assign(process.env, { VERCEL_TOKEN: 't', VERCEL_TEAM_ID: 't', VERCEL_PROJECT_ID: 'p' });
  expect((await test('code-execution')).missingEnv ?? []).toEqual([]);

  expect((await test('firecrawl-crawl')).message).toBe('Dry run completed successfully.'); // installed here
});

it('test --live gives a tool the arguments it takes, and prints only JSON with --json', async () => {
  const service = await startService(({ method }) => ({
    body: method === 'POST' ? { success: true, id: 'job', url: 'x' } : { success: true, status: 'completed', total: 0, completed: 0, data: [] },
  }));
  try {
    Object.assign(process.env, { FIRECRAWL_API_KEY: 'k', FIRECRAWL_API_URL: service.url });
    expect((await runCli('tools', 'test', 'firecrawl-crawl', '--live', '--json')).json.data).toMatchObject({ status: 'success', result: { pages: [] } });
    expect(JSON.parse(service.requests[0].body).url).toBe('https://example.com');
  } finally {
    await service.close();
  }
});

/** A command that did not do what was asked ends with an exit code above 0, and with --json prints JSON alone. */
import fs from 'fs';
import os from 'os';
import path from 'path';
import { runCli } from '../../helpers/run-cli';

const saved = { ...process.env };
const cwd = process.cwd();
let dir: string;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-exit-'));
  process.chdir(dir);
  process.env.PRAISONAI_HOME = dir;
  delete process.env.GROQ_API_KEY;
});
afterEach(() => {
  process.chdir(cwd);
  process.env = { ...saved };
  fs.rmSync(dir, { recursive: true, force: true });
});

it.each([
  [2, 'providers test'],
  [2, 'providers test nosuch'],
  [5, 'providers test groq'],
  [2, 'providers doctor nosuch'],
  [2, 'providers info'],
  [2, 'observability test nosuch'],
  [2, 'observability doctor nosuch'],
  [2, 'chat hi --profile nosuch'],
  [2, 'agents run hi --profile nosuch'],
  [2, 'memory list --profile constructor'],
  [2, 'session list --profile'],
  [2, 'agents run hi --process nosuch'],
  [2, 'eval accuracy --input hi'],
  [2, 'eval accuracy --input hi --expected yes --iterations none'],
  [2, 'eval reliability --input hi'],
  [2, 'eval judge'],
  [2, 'agent hi --session-id'],
  [2, 'mcp add far http://127.0.0.1:1/mcp --token x'],
  [2, 'mcp add far http://127.0.0.1:1/mcp --header x'],
  [2, 'planning todo nonsense'],
  [2, 'planning todo complete 1'],
  [1, 'jobs add'],
  [1, 'jobs get'],
  [1, 'checkpoints export nosuch'],
  [1, 'autonomy set nosuch'],
  [1, 'autonomy policies nosuch'],
  [1, 'cost add gpt-4o abc 1'],
  [1, 'git status'],
  [1, 'n8n trigger'],
  [1, 'sandbox exec'],
  [1, 'external-agents run'],
  [1, 'fast-context query'],
  [1, 'scheduler create'],
])('ends with %i: %s', async (code, line) => {
  const asJson = await runCli(...line.split(' '), '--json');
  expect(asJson).toMatchObject({ code, err: '' });
  expect(asJson.json).toMatchObject({ success: false, error: expect.anything() });
  expect(await runCli(...line.split(' '))).toMatchObject({ code, err: expect.stringMatching(/\S/) });
});

it.each([
  'agent hi', 'agents run hi', 'chat hi', 'run hi', 'eval accuracy --input hi --expected yes', 'workflow flow.yaml',
])('says with code 5 that the key is missing, and shows the stack with --verbose: %s', async (line) => {
  fs.writeFileSync('flow.yaml', 'steps:\n  - name: one\n    task: hi\n');
  delete process.env.OPENAI_API_KEY;
  const { code, json } = await runCli(...line.split(' '), '--json', '--verbose');
  const message = expect.stringContaining('OPENAI_API_KEY not found');
  const details = line.startsWith('workflow') ? { details: { results: { one: { status: 'failed', error: message } } } } : {};
  expect({ code, json }).toEqual({ code: 5, json: { success: false, error: { code: 'MISSING_API_KEY', message, ...details } } });

  const quiet = await runCli(...line.split(' '));
  expect(quiet).toMatchObject({ code: 5, err: expect.stringMatching(/✗ .*OPENAI_API_KEY not found/), out: expect.not.stringContaining(' at ') });
  expect(await runCli(...line.split(' '), '--verbose')).toMatchObject({ code: 5, out: expect.stringMatching(/\n +at /) });
});

it('names the profiles there are, and goes on without an unknown one of the environment', async () => {
  fs.writeFileSync('.praisonai.yaml', 'profiles:\n  fast:\n    model: quick\n');
  expect(await runCli('memory', 'list', '--profile', 'fast')).toMatchObject({ code: 0, err: '' });
  expect((await runCli('memory', 'list', '--profile', 'fsat')).err).toContain('Unknown profile: fsat. The config file has: fast.');
  process.env.PRAISONAI_PROFILE = 'fsat';
  expect(await runCli('guardrail', 'help')).toMatchObject({ code: 0, err: expect.stringContaining('PRAISONAI_PROFILE names an unknown profile') });
});

it('observability list says which package has to be installed', async () => {
  const { json } = await runCli('observability', 'list', '--json');
  const needed = json.data.providers.filter((tool: any) => tool.needsPackage).map((tool: any) => tool.name);
  expect(needed).toEqual(['langfuse']);
});

it('llm validate ends with 1 when a check failed, also with --json', async () => {
  const { code, json } = await runCli('llm', 'validate', 'groq', '--json');
  expect({ code, valid: json.data.valid }).toEqual({ code: 1, valid: false });
});

it('observability test console prints its trace beside the JSON', async () => {
  const { code, json, err } = await runCli('observability', 'test', 'console', '--json');
  expect({ code, json }).toMatchObject({ code: 0, json: { success: true, data: { status: 'recorded' } } });
  expect(err).toContain('test-trace');
});

(process.platform === 'win32' ? it.skip : it)('external-agents run gives the program no input to wait for, and its failure as exit code', async () => {
  fs.writeFileSync(path.join(dir, 'claude'), '#!/bin/sh\ncat\necho said "$2"\n[ "$2" != fail ]\n', { mode: 0o755 });
  process.env.PATH = `${dir}:${saved.PATH}`;
  expect(await runCli('external-agents', 'run', 'claude', 'hello')).toMatchObject({ code: 0, out: expect.stringContaining('said hello') });
  const failed = await runCli('external-agents', 'run', 'claude', 'fail', '--json');
  expect({ code: failed.code, json: failed.json }).toMatchObject({ code: 1, json: { success: false, exitCode: 1 } });
});

it('prompt-expand names the strategies when it does not know the one asked for', async () => {
  process.env.OPENAI_API_KEY = 'dummy';
  const { code, json } = await runCli('prompt-expand', 'a cat', '--strategy', 'weird', '--json');
  expect(code).toBe(1);
  expect(json.error.message).toContain('detail, context');
});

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

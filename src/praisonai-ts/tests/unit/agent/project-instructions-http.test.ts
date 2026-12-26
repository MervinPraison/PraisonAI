/** `AGENTS.md` and the other instruction files of a project, from real folders to the request a server receives. */
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import { dirname, join } from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { Logger } from '../../../src/utils/logger';

let server: ModelServer;
let top: string;
let dir: string;
let warned: jest.SpyInstance;
const env = { ...process.env };
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => {
  top = realpathSync(mkdtempSync(join(tmpdir(), 'rules-')));
  dir = join(top, 'repo');
  mkdirSync(join(dir, '.git'), { recursive: true });
  process.env.PRAISONAI_HOME = join(top, 'home');
  delete process.env.PRAISONAI_INSTRUCTION_FILES;
  jest.spyOn(process, 'cwd').mockImplementation(() => dir);
  warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
  server.requests.length = 0;
  server.setScript(() => ({ text: 'ok' }));
});
afterEach(() => {
  jest.restoreAllMocks();
  rmSync(top, { recursive: true, force: true });
  process.env.PRAISONAI_INSTRUCTION_FILES = env.PRAISONAI_INSTRUCTION_FILES;
  if (env.PRAISONAI_HOME === undefined) delete process.env.PRAISONAI_HOME; else process.env.PRAISONAI_HOME = env.PRAISONAI_HOME;
});

const write = (path: string, text: string) => { mkdirSync(dirname(join(dir, path)), { recursive: true }); writeFileSync(join(dir, path), text); };
const make = (config: object = {}) =>
  new Agent({ instructions: 'You help.', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, markdown: false, ...config } as any);
async function system(config: object = {}, prompt = 'hi'): Promise<string> {
  server.requests.length = 0;
  await make(config).chat(prompt);
  return String(server.requests[0].messages[0].content);
}

it('reads them by default, and `rules` or the environment turns that off', async () => {
  write('AGENTS.md', 'Use tabs.');
  for (const rules of [undefined, true, [], {}, { charBudget: 500 }]) {
    await expect(system({ rules })).resolves.toContain('Use tabs.');
  }
  for (const rules of [false, { instructionFiles: false }, { instructionFiles: false, files: ['AGENTS.md'] }]) {
    await expect(system({ rules })).resolves.toBe('You help.');
  }
  process.env.PRAISONAI_INSTRUCTION_FILES = 'false';
  for (const rules of [undefined, true, []]) await expect(system({ rules })).resolves.toBe('You help.');
  // An agent that asks for them by itself gets them.
  for (const rules of [{ instructionFiles: true }, { files: ['AGENTS.md'] }]) await expect(system({ rules })).resolves.toContain('Use tabs.');
});

it('gives the model AGENTS.md, says so once, and reads it once', async () => {
  write('AGENTS.md', '\uFEFFUse tabs.\n');
  const agent = make();
  await agent.chat('one');
  write('AGENTS.md', 'Changed.');
  await agent.chat('two');
  for (const request of server.requests) {
    expect(request.messages[0].content).toBe('You help.\n\n## Rules (Guidelines you must follow)\n## agents: OpenAI Codex CLI instructions\nUse tabs.\n');
  }
  expect(warned.mock.calls).toEqual([[expect.stringMatching(/^Applied rules: .*AGENTS\.md \(~\d+ tokens in each request; rules: false or PRAISONAI_INSTRUCTION_FILES=false turns this off\)$/)]]);
});

it('sends nothing more without such files, or with rules: false', async () => {
  await expect(system()).resolves.toBe('You help.');
  write('CLAUDE.md', 'x');
  await expect(system({ rules: false })).resolves.toBe('You help.');
});

it('finds a file that is added after an agent looked for one in vain', async () => {
  const files = ['AGENTS.md', '.cursor/rules/a.md', '../home/rules/mine.md'];
  mkdirSync(join(top, 'home'));
  // A folder that changed a moment ago is looked at again anyway.
  const now = Date.now();
  let hour = 0;
  const age = () => { hour++; jest.spyOn(Date, 'now').mockImplementation(() => now + hour * 3_600_000); };
  // A link that leads nowhere yet: its folder does not change when the file appears.
  mkdirSync(join(dir, 'docs'));
  symlinkSync(join(dir, 'docs', 'later.md'), join(dir, 'AGENTS.md'));
  age();
  await expect(system()).resolves.toBe('You help.');
  write('docs/later.md', 'linked');
  await expect(system()).resolves.toContain('linked');
  rmSync(join(dir, 'AGENTS.md'));

  for (const file of files) {
    age();
    await expect(system()).resolves.toBe('You help.');
    await expect(system()).resolves.toBe('You help.');
    write(file, `from ${file}`);
    await expect(system()).resolves.toContain(`from ${file}`);
    rmSync(join(dir, file));
  }
});

it('orders them: named files, local ones, the nearest folder, tool folders, the user\'s own', async () => {
  write('AGENTS.md', 'of the repository');
  write('CLAUDE.md', 'claude');
  write('CLAUDE.local.md', 'local');
  write('.praisonai/rules/style.md', '---\ndescription: "House style"\npriority: 7\n---\nstyle');
  write('.cursor/rules/c.mdc', 'cursor');
  write('../home/rules/mine.txt', 'mine');
  write('docs/a.md', 'named');
  const text = await system({ rules: { files: ['docs/*.md'] } });
  expect(text.match(/^## .*/gm)).toEqual([
    '## Rules (Guidelines you must follow)', '## a: Instructions from a.md', '## claude_local: Claude Code local overrides',
    '## claude: Claude Code memory instructions', '## agents: OpenAI Codex CLI instructions', '## c', '## style: House style', '## mine',
  ]);

  write('packages/app/AGENTS.md', 'of the app');
  const nearest = await system({ rules: { workspacePath: join(dir, 'packages', 'app') } });
  expect(nearest.indexOf('of the app')).toBeLessThan(nearest.indexOf('of the repository'));
  expect(nearest.indexOf('of the repository')).toBeLessThan(nearest.indexOf('## style'));
});

it('gives the rules of a subfolder once, the nearest first', async () => {
  write('packages/.praisonai/rules/style.md', 'of the packages');
  write('packages/app/.praisonai/rules/style.md', 'of the app');
  write('packages/app/.claude/rules/c.md', 'claude');
  write('.praisonai/rules/style.md', 'of the repository');
  const app = join(dir, 'packages', 'app');
  jest.spyOn(process, 'cwd').mockImplementation(() => app);
  const text = await system();
  expect(text.match(/^(of the|claude).*/gm)).toEqual(['claude', 'of the app', 'of the packages', 'of the repository']);
});

it('leaves out manual rules and settings it cannot read, and adds file rules when the file is named', async () => {
  write('.praisonai/rules/manual.md', '---\nactivation: manual\n---\nonly by hand');
  write('.praisonai/rules/broken.md', '---\npriority: high\n---\nbroken');
  write('.praisonai/rules/ts.md', '---\nactivation: glob\nglobs:\n  - "src/**/*.ts"\n  - \'*.tsx\'\n---\ntypescript only');
  await expect(system()).resolves.toBe('You help.');
  const text = await system({}, 'Fix src/a/b.ts please');
  expect(text).toBe('You help.\n\n## Path-Scoped Rules (apply to the files being worked on)\n## ts\ntypescript only\n');
  await expect(system({}, 'Fix lib/b.ts')).resolves.toBe('You help.');
  await expect(system({}, 'Fix lib/b.tsx')).resolves.toContain('typescript only');
});

it('includes @files of the project, and none from outside', async () => {
  write('../secret.txt', 'SECRET');
  write('docs/more.md', 'more, and @AGENTS.md @./deep');
  write('docs/deep.md', 'deep');
  write('AGENTS.md', 'See @docs/more.md. Mail me@example.com, not `@docs/more.md` or @../secret.txt');
  symlinkSync(join(top, 'secret.txt'), join(dir, '.cursorrules'));
  const text = await system();
  expect(text).toContain('See more, and @AGENTS.md deep. Mail me@example.com, not `@docs/more.md` or @../secret.txt');
  expect(text).not.toContain('SECRET');
  expect(warned.mock.calls.join()).toContain('is outside the project');
});

it('sends no file that holds keys, whatever its name in the project', async () => {
  const secret = ['.env', '.env.local', '.envrc', 'prod.env', 'config/.ENV', 'server.pem', 'keys/id_rsa', 'keys/id_ed25519', 'tls.key', '.npmrc', 'credentials.json'];
  for (const path of secret) write(path, 'SECRET');
  symlinkSync(join(dir, '.env'), join(dir, 'notes.md'));
  symlinkSync(join(dir, '.env'), join(dir, 'CLAUDE.md'));
  mkdirSync(join(dir, '.praisonai/rules'), { recursive: true });
  symlinkSync(join(dir, '.env'), join(dir, '.praisonai/rules/all.md'));
  write('.env.example', 'NAME=example');
  write('docs/env.md', 'About the environment.');
  write('AGENTS.md', `${[...secret, 'notes.md'].map((path) => `@${path}`).join('\n')}\n@.env.example\n@docs/env.md`);
  const text = await system();
  expect(text).not.toContain('SECRET');
  expect(text).toContain('@.env\n@.env.local');
  expect(text).toContain('NAME=example\nAbout the environment.');
  for (const path of [...secret, 'notes.md']) expect(warned.mock.calls.join('\n')).toContain(`@${path} was not included: it may hold keys`);
});

it('keeps to the budget', async () => {
  write('AGENTS.md', 'a'.repeat(50_000));
  const all = await system();
  expect(all.length).toBeLessThan(10_100);
  expect(all).toContain('... (truncated)');
  expect((await system({ rules: { charBudget: 200 } })).length).toBeLessThan(260);
});

it('takes the same option for output rules, alone or together', async () => {
  write('AGENTS.md', 'Use tabs.');
  const noOk = { id: 'r', pattern: 'ok', action: 'block' };
  await expect(system({ rules: true })).resolves.toContain('Use tabs.');
  for (const rules of [[noOk], { rules: [noOk], charBudget: 500 }]) {
    await expect(system({ rules })).rejects.toThrow('blocked by rules');
    expect(server.requests[0].messages[0].content).toContain('Use tabs.');
  }
});

it('says when a named file does not exist', async () => {
  await system({ rules: { files: ['nope.md'] } });
  expect(warned.mock.calls.join()).toContain('nothing was found for "nope.md"');
});

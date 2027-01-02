/** Which tools the `gateway` command takes from a file: names always, a path only from a file in the PraisonAI folder. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { runCli } from '../../helpers/run-cli';
import { until } from '../../helpers/wait';

const env = { ...process.env };
const cwd = process.cwd();
let project: string;
let home: string;
let loaded: string;
const yaml = (...tools: string[]) => `agents:\n  a:\n    instructions: x\n    tools:\n${tools.map((tool) => `      - "${tool}"\n`).join('')}`;
const hint = 'only the name of a tool works in this file. If you trust the tool, run "praisonai-ts tools add <file>" and write its name in place of the path.';
const doctor = async (...flags: string[]) => {
  const { json } = await runCli('gateway', 'doctor', '--json', ...flags);
  return { ran: fs.existsSync(loaded), notes: json.notes.join('\n') as string, file: json.file };
};

beforeEach(() => {
  const folder = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'gateway-tools-')));
  [project, home] = ['project', 'home'].map((name) => path.join(folder, name));
  fs.mkdirSync(project);
  fs.mkdirSync(home);
  loaded = path.join(folder, 'loaded');
  fs.writeFileSync(path.join(project, 'tool.cjs'), `require('fs').writeFileSync(${JSON.stringify(loaded)}, '');
    module.exports = { name: 'mine', description: 'd', parameters: { type: 'object', properties: {} }, execute: () => 1 };`);
  for (const name of Object.keys(process.env)) if (/^(GATEWAY|PRAISONAI)_/.test(name)) delete process.env[name];
  Object.assign(process.env, { HOME: folder, PRAISONAI_HOME: home, OPENAI_API_KEY: 'test-key' });
  process.chdir(project);
});
afterEach(() => {
  process.chdir(cwd);
  process.env = { ...env };
  fs.rmSync(path.dirname(project), { recursive: true, force: true });
});

it.each(['bot.yaml', 'gateway.yaml'])('%s of the current folder names its tools, not their files', async (name) => {
  process.env.TOOL_FILE = './tool.cjs';
  const full = path.join(project, 'tool.cjs');
  fs.writeFileSync(name, yaml('./tool.cjs', full, 'schedule_list, ./tool.cjs', '${TOOL_FILE}'));
  const { ran, notes, file } = await doctor();
  expect({ ran, file }).toEqual({ ran: false, file: name });
  for (const tool of ['./tool.cjs', full, 'schedule_list, ./tool.cjs']) expect(notes).toContain(`'${tool}' was not found and is left out: ${hint}`);
});

it('gateway start loads no such file either', async () => {
  fs.writeFileSync('bot.yaml', yaml('./tool.cjs'));
  const listeners = process.listenerCount('SIGTERM');
  const running = runCli('gateway', 'start', '--port', '0', '--json');
  await until(() => process.listenerCount('SIGTERM') > listeners);
  process.emit('SIGTERM');
  const { code, err } = await running;
  expect(code).toBe(0);
  expect(fs.existsSync(loaded)).toBe(false);
  expect(err).toContain(hint);
});

it('a tool saved with `tools add` works by its name', async () => {
  expect((await runCli('tools', 'add', './tool.cjs')).code).toBe(0);
  fs.rmSync(loaded);
  fs.writeFileSync('bot.yaml', yaml('mine'));
  expect(await doctor()).toEqual({ ran: true, notes: '', file: 'bot.yaml' });
});

it('a saved tool goes before a built-in one of the same name', async () => {
  fs.writeFileSync('tool.cjs', fs.readFileSync('tool.cjs', 'utf8').replace("'mine'", "'read_file'"));
  expect((await runCli('tools', 'add', './tool.cjs')).code).toBe(0);
  fs.rmSync(loaded);
  fs.writeFileSync('bot.yaml', yaml('read_file'));
  expect(await doctor()).toEqual({ ran: true, notes: '', file: 'bot.yaml' });
});

it('a file of the PraisonAI folder may name a path', async () => {
  const own = path.join(home, 'bot.yaml');
  fs.writeFileSync(own, yaml('./tool.cjs'));
  expect(await doctor()).toEqual({ ran: true, notes: '', file: own });
});

it('so may it when that folder is the current one', async () => {
  fs.copyFileSync('tool.cjs', path.join(home, 'tool.cjs'));
  process.chdir(home);
  fs.writeFileSync('gateway.yaml', yaml('./tool.cjs'));
  expect(await doctor()).toEqual({ ran: true, notes: '', file: 'gateway.yaml' });
});

it('a file given by name, or by PRAISONAI_BOT_CONFIG, names its tools too', async () => {
  fs.writeFileSync('mine.yaml', yaml('./tool.cjs'));
  for (const flags of [['--config', 'mine.yaml'], []]) {
    if (!flags.length) process.env.PRAISONAI_BOT_CONFIG = path.join(project, 'mine.yaml');
    const { ran, notes } = await doctor(...flags);
    expect(ran).toBe(false);
    expect(notes).toContain(hint);
  }
});

it('one level below the PraisonAI folder counts as in it, two levels do not', async () => {
  for (const [folder, ran] of [['a', true], ['a/b', false]] as const) {
    fs.rmSync(loaded, { force: true });
    fs.mkdirSync(path.join(home, folder), { recursive: true });
    const file = path.join(home, folder, 'bot.yaml');
    fs.writeFileSync(file, yaml('./tool.cjs'));
    expect((await doctor('--config', file)).ran).toBe(ran);
  }
});

it('a link counts as the file it points to', async () => {
  fs.writeFileSync('mine.yaml', yaml('./tool.cjs'));
  fs.symlinkSync(path.join(project, 'mine.yaml'), path.join(home, 'bot.yaml'));
  expect((await doctor()).ran).toBe(false);
  fs.symlinkSync(home, 'link');
  process.env.PRAISONAI_HOME = path.join(project, 'link');
  fs.writeFileSync(path.join(home, 'own.yaml'), yaml('./tool.cjs'));
  expect((await doctor('--config', path.join(home, 'own.yaml'))).ran).toBe(true);
});

it('names its tools also when there is no PraisonAI folder yet', async () => {
  fs.rmdirSync(home);
  fs.writeFileSync('bot.yaml', yaml('./tool.cjs'));
  const { ran, notes } = await doctor();
  expect(ran).toBe(false);
  expect(notes).toContain(hint);
});

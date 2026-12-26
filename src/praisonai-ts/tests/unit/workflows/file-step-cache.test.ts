/** `FileStepCache`: a flow goes on in a new process. */
import { spawn, type ChildProcess } from 'child_process';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { runCli } from '../../helpers/run-cli';
import { AgentFlow, FileStepCache, Task } from '../../../src';
import { Logger } from '../../../src/utils/logger';

let folder: string;
let file: string;
beforeEach(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-steps-'));
  file = path.join(folder, 'run.json');
});
const children: ChildProcess[] = [];
afterEach(() => children.splice(0).forEach((child) => child.kill('SIGKILL')));
afterEach(() => fs.rmSync(folder, { recursive: true, force: true }));

const saved = () => JSON.parse(fs.readFileSync(file, 'utf8'));
const entry = (output: unknown) => ({ output, variables: {} });
const source = (name: string) => JSON.stringify(path.resolve(__dirname, '../../../src', name));
const start = (program: string) => {
  const child = spawn(process.execPath, ['-r', 'ts-node/register/transpile-only', '-e', program], { stdio: ['pipe', 'pipe', 'inherit'] });
  children.push(child);
  let said = '';
  const waiting: Array<() => void> = [];
  child.stdout.on('data', (data) => { said += data; waiting.forEach((check) => check()); });
  return {
    child,
    said: () => said,
    until: (text: string) => new Promise<void>((resolve, reject) => {
      child.on('close', () => reject(new Error(`It ended before it said ${text}: ${said}`)));
      const check = () => { if (said.includes(text)) resolve(); };
      waiting.push(check);
      check();
    }),
    ended: new Promise<number | string | null>((resolve) => child.on('close', (code, signal) => resolve(code ?? signal))),
  };
};

it('a process is killed in step 3, and the next one runs only that step', async () => {
  // The agents have no name, so each process gives them others.
  const program = (last: string) => `
    const { AgentFlow, Task } = require(${source('workflows/index.ts')});
    const { FileStepCache } = require(${source('workflows/file-step-cache.ts')});
    const { Agent } = require(${source('agent/simple.ts')});
    const { mockModel } = require(${source('testing.ts')});
    const say = (text) => process.stdout.write(text + ';');
    const agent = (instructions) => new Agent({ instructions, verbose: false, llm: mockModel(({ messages }) => { say(instructions); return instructions + ' ' + messages.length; }) });
    const writer = agent('one');
    const steps = [
      writer,
      new Task({ name: 'two', execute: (input, context) => { say('two'); context.set('from', { two: [1] }); return { input }; } }),
      new Task({ name: 'three', execute: async (input, context) => { say('three'); if (process.argv[1] === 'hang') await new Promise((r) => setInterval(r, 1e6)); return context.get('from'); } }),
    ];
    const flow = new AgentFlow({ name: 'f', steps, cache: new FileStepCache(${JSON.stringify(file)}) }).agent(writer, 'What was the last word?');
    flow.run('tea').then(({ output, results }) => say(JSON.stringify([output, results.map((r) => r.cached ?? false), writer.getHistory().length])));`
    .replace('process.argv[1]', JSON.stringify(last));
  const first = start(program('hang'));
  await first.until('three;');
  first.child.kill('SIGKILL');
  await first.ended;
  expect(first.said()).toBe('one;two;three;');

  const second = start(program(''));
  expect(await second.ended).toBe(0);
  expect(second.said()).toMatch(/^three;/);
  expect(second.said()).toContain('[true,true,false,false],4]');
}, 60_000);

it('processes that write at the same time lose nothing', async () => {
  const program = (name: string) => `
    const { FileStepCache } = require(${source('workflows/file-step-cache.ts')});
    const cache = new FileStepCache(${JSON.stringify(file)});
    process.stdout.write('ready');
    process.stdin.once('data', async () => {
      for (let i = 0; i < 20; i++) {
        await cache.set('${name}' + i, { output: i, variables: {} });
        if ((await cache.get('${name}' + i)).output !== i) process.exit(3);
      }
      process.exit(0);
    });`;
  const programs = ['p', 'q', 'r'].map((name) => start(program(name)));
  await Promise.all(programs.map((one) => one.until('ready')));
  for (const { child } of programs) child.stdin.write('go');
  expect(await Promise.all(programs.map((one) => one.ended))).toEqual([0, 0, 0]);
  expect(Object.keys(saved())).toHaveLength(60);
  expect(fs.readdirSync(folder)).toEqual(['run.json']);
}, 60_000);

it('a process that ends in the middle of writing leaves the file as it was', async () => {
  const cache = new FileStepCache(file);
  await cache.set('a', entry(1));
  const { ended } = start(`
    const fs = require('fs');
    const { writeFileSync } = fs;
    fs.writeFileSync = (name, text, options) => { writeFileSync(name, text.slice(0, 20), options); process.kill(process.pid, 'SIGKILL'); };
    const { FileStepCache } = require(${source('workflows/file-step-cache.ts')});
    new FileStepCache(${JSON.stringify(file)}).set('b', { output: 2, variables: {} });`);
  await ended;
  expect(Object.keys(saved())).toEqual(['a']);
  expect(await cache.get('a')).toEqual(entry(1));
  // It left its lock behind, which counts for ten seconds.
  const old = new Date(Date.now() - 60_000);
  fs.utimesSync(`${file}.lock`, old, old);
  await cache.set('c', entry(3));
  expect(Object.keys(saved())).toEqual(['a', 'c']);
}, 60_000);

it('the file can be read by people, and only by its owner', async () => {
  const cache = new FileStepCache(path.join(folder, 'new', 'run.json'));
  await new AgentFlow({ cache, steps: [new Task({ name: 'one', execute: (_i, context) => { context.set('a', 1); return 'done'; } })] }).run('x');
  file = cache.path;
  expect(fs.readFileSync(file, 'utf8')).toMatch(/^\{\n  "[0-9a-f]{32}": \{\n    "output": "done",\n    "variables": \{\n      "a": 1\n    \}\n  \}\n\}$/);
  if (process.platform !== 'win32') expect(fs.statSync(file).mode & 0o777).toBe(0o600);
});

it('sees what others write, and that the file was removed', async () => {
  const [one, two] = [new FileStepCache(file), new FileStepCache(file)];
  expect(await one.get('a')).toBeUndefined();
  await two.set('a', entry(1));
  expect(await one.get('a')).toEqual(entry(1));
  await two.set('a', entry(2));
  expect(await one.get('a')).toEqual(entry(2));
  await two.clear();
  expect(fs.readdirSync(folder)).toEqual([]);
  expect(await one.get('a')).toBeUndefined();
  await one.clear();
});

it('~ is the home folder', () => {
  const home = jest.spyOn(os, 'homedir').mockReturnValue(folder);
  try {
    expect(new FileStepCache('~/run.json').path).toBe(file);
    expect(new FileStepCache('~run.json').path).toBe(path.resolve('~run.json'));
  } finally {
    home.mockRestore();
  }
});

it.each([['[]', 'is not a step cache file.'], ['7', 'is not a step cache file.'], ['null', 'is not a step cache file.'], ['{"a": {"out', 'is not valid JSON.']])(
  'refuses a file that holds %s, and does not change it', async (text, message) => {
    const cache = new FileStepCache(file);
    fs.writeFileSync(file, text);
    expect(() => new FileStepCache(file)).toThrow(`${file} ${message}`);
    await expect(cache.get('a')).rejects.toThrow(message);
    await expect(cache.set('a', entry(1))).rejects.toThrow(message);
    expect(fs.readFileSync(file, 'utf8')).toBe(text);
    expect(fs.readdirSync(folder)).toEqual(['run.json']);
  });

it.each([[new Date(0)], [new Map()], [[undefined]], [NaN]])('refuses %p, which JSON would change', async (value) => {
  await expect(new FileStepCache(file).set('a', entry(value))).rejects.toThrow(/^output(\.0)? is /);
  expect(fs.existsSync(file)).toBe(false);
});

it('a file that cannot be written does not stop the flow', async () => {
  const warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
  try {
    fs.writeFileSync(path.join(folder, 'taken'), '');
    fs.writeFileSync(file, '{}');
    const cache = new FileStepCache(file);
    (cache as any).path = path.join(folder, 'taken', 'run.json');
    const { output } = await new AgentFlow({ name: 'f', cache, steps: [new Task({ name: 'one', execute: () => 'done' })] }).run('x');
    expect(output).toBe('done');
    expect(warned.mock.calls.map(([message]) => message)).toEqual([
      expect.stringMatching(/^Flow f: the step cache could not be read: ENOTDIR/), expect.stringMatching(/^Flow f: the step cache could not be written: E/),
    ]);
  } finally {
    warned.mockRestore();
  }
});

it('on Windows tries again when another process has the file open', async () => {
  const cache = new FileStepCache(file);
  const platform = Object.getOwnPropertyDescriptor(process, 'platform')!;
  const busy = (): never => { throw Object.assign(new Error('busy'), { code: 'EPERM' }); };
  const calls = [
    jest.spyOn(fs, 'renameSync').mockImplementationOnce(busy),
    jest.spyOn(fs, 'readFileSync').mockImplementationOnce(busy),
    jest.spyOn(fs.promises, 'rm').mockImplementationOnce(async () => busy()),
  ];
  try {
    Object.defineProperty(process, 'platform', { ...platform, value: 'win32' });
    await cache.set('a', entry(1));
    expect(await cache.get('a')).toEqual(entry(1));
    calls[1].mockImplementationOnce(busy);
    await cache.set('b', entry(2));
    expect(await cache.get('b')).toEqual(entry(2));
    await cache.clear();
  } finally {
    Object.defineProperty(process, 'platform', platform);
    calls.forEach((call) => call.mockRestore());
  }
  expect(fs.readdirSync(folder)).toEqual([]);
});

describe('praisonai-ts workflow --cache', () => {
  const { env } = process;
  const cwd = process.cwd();
  let server: ModelServer;
  let broken: boolean;
  beforeEach(async () => {
    broken = true;
    server = await startModelServer(({ messages }) => {
      const question = messages[messages.length - 1].content;
      return broken && question.startsWith('Second') ? { status: 400 } : { text: `re ${question.split('\n')[0]}` };
    });
    process.chdir(folder);
    process.env = { ...env, PRAISONAI_HOME: path.join(folder, 'home'), OPENAI_API_KEY: 'dummy', OPENAI_BASE_URL: server.url };
    fs.writeFileSync('flow.yaml', 'name: My flow\nagents:\n  w: {llm: gpt-4o-mini}\nsteps:\n  - {agent: w, name: one, action: First}\n  - {agent: w, name: two, action: Second}\n');
  });
  afterEach(async () => {
    process.chdir(cwd);
    process.env = env;
    await server.close();
  });
  const asked = () => server.requests.splice(0).map(({ messages }) => messages[messages.length - 1].content.split('\n')[0]);

  it.each([[['--cache'], 'home/runs/flow-'], [['--cache', 'run.json'], 'run.json']])('%j goes on with the step that failed', async (flags, place) => {
    expect((await runCli('workflow', 'flow.yaml', ...flags)).code).not.toBe(0);
    expect(asked()).toEqual(['First', 'Second']);
    broken = false;
    const { code, out } = await runCli('workflow', 'flow.yaml', ...flags);
    expect({ code, asked: asked() }).toEqual({ code: 0, asked: ['Second'] });
    expect(out).toContain('one was taken from the cache');
    expect(out).toContain(place.split('/').join(path.sep));
    const { json } = await runCli('workflow', 'flow.yaml', ...flags, '--json');
    expect(json.data.results).toMatchObject({ one: { status: 'completed', cached: true }, two: { cached: true, output: 're Second' } });
    expect((await runCli('workflow', 'flow.yaml')).code).toBe(0);
    expect(asked()).toEqual(['First', 'Second']);
  });

  it('may stand before the file', async () => {
    broken = false;
    expect((await runCli('workflow', '--cache', 'flow.yaml')).code).toBe(0);
    expect((await runCli('workflow', '--cache', 'run.json', 'flow.yaml')).code).toBe(0);
    expect(fs.existsSync('run.json')).toBe(true);
  });

  it('says what is wrong', async () => {
    fs.writeFileSync('tasks.yaml', 'steps:\n  - {name: one, task: hi}\n');
    const { code, err } = await runCli('workflow', 'tasks.yaml', '--cache');
    expect(code).not.toBe(0);
    expect(err).toContain('--cache does not work with this file');
    expect(asked()).toEqual([]);
  });
});

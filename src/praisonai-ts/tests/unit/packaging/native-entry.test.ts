/** `praisonai/mobile` for React Native: the file that Metro gets, run with no more than React Native has. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import * as vm from 'vm';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';

const { buildNativeEntry, onlyDependencies } = require('../../../scripts/native-entry.js');
const ROOT = path.resolve(__dirname, '..', '..', '..');

let dir: string;
let code: string;
let model: ModelServer;

beforeAll(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-native-'));
  const file = path.join(dir, 'mobile.native.js');
  await buildNativeEntry(file, path.join(ROOT, 'src', 'mobile.ts'));
  code = fs.readFileSync(file, 'utf8');
  model = await startModelServer((request) => (/weather/.test(request.messages[request.messages.length - 1].content)
    ? { tools: [{ name: 'weather', args: { city: 'Rome' } }] }
    : { text: 'one two' }));
}, 60_000);
afterAll(async () => {
  await model.close();
  fs.rmSync(dir, { recursive: true });
});

/** React Native's fetch: the whole answer at once, without a body to read from. */
const nativeFetch = async (url: string, init: RequestInit) => {
  const response = await fetch(url, init);
  const text = await response.text();
  return { ok: response.ok, status: response.status, headers: response.headers, text: async () => text, json: async () => JSON.parse(text) };
};

function load(output: object = {}, own: object = {}): any {
  const module = { exports: {} as any };
  const globals: Record<string, unknown> = {
    module, exports: module.exports, console: { ...console, log() {}, warn() {}, error() {}, ...output },
    // Metro finds these two by name; anything else would have failed the build.
    require: (name: string) => {
      if (!/^openai(\/|$)/.test(name)) throw new Error(`Metro could not resolve ${name}`);
      return require(name);
    },
    setTimeout, clearTimeout, setInterval, clearInterval, setImmediate, queueMicrotask, TextEncoder,
    AbortController, Headers, URL, URLSearchParams, process: { env: {} }, navigator: { product: 'ReactNative' }, fetch: nativeFetch, ...own,
  };
  globals.global = globals.window = globals.self = globals;
  vm.runInNewContext(code, globals);
  return module.exports;
}

it('names nothing that Metro cannot find or work out', () => {
  const named = [...code.matchAll(/(?<![.\w])require\(([^)]*)\)/g)].map((match) => match[1]);
  expect(named.filter((name) => !/^"openai(\/[\w/]+)?"$/.test(name))).toEqual([]);
  expect(code.replace(/\/\/.*|\/\*[\s\S]*?\*\//g, '')).not.toMatch(/(?<![.\w])import\(/);
});

it('takes the path of the entry for a file on Windows, and other names for packages', () => {
  const onResolve = jest.fn();
  onlyDependencies.setup({ onResolve, onLoad() {} });
  const [{ filter }, resolve] = onResolve.mock.calls[0];
  const find = (name: string, kind: string) => (filter.test(name) ? resolve({ path: name, kind }) : undefined);
  expect(find('C:\\praisonai\\dist\\esm\\mobile.js', 'entry-point')).toBeUndefined();
  expect(find('openai/core/error', 'import-statement')).toEqual({ path: 'openai/core/error', external: true });
  expect(find('pg', 'dynamic-import')).toEqual({ path: 'pg', namespace: 'absent' });
});

it('runs an agent with tools in React Native', async () => {
  const { Agent } = load();
  const weather = { name: 'weather', description: 'w', parameters: { type: 'object', properties: { city: { type: 'string' } } }, execute: async ({ city }: any) => `${city} sunny` };
  const agent = () => new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: model.url, tools: [weather] });
  expect(await agent().start('hi')).toBe('one two');
  const seen: string[] = [];
  for await (const event of agent().streamEvents('weather')) seen.push(event.output ?? event.type);
  expect([seen[0], seen[1], seen[seen.length - 1]]).toEqual(['tool_call', 'Rome sunny', 'finish']);
});

/** The `abort-controller` package, which React Native 0.79 to 0.86 uses: its signals have no `reason`. */
class OldAbortController {
  signal = Object.assign(new EventTarget(), { aborted: false });
  abort(): void {
    if (this.signal.aborted) return;
    this.signal.aborted = true;
    this.signal.dispatchEvent(new Event('abort'));
  }
}

it('streams with the AbortController of React Native 0.79', async () => {
  let gate: Promise<void> | undefined;
  let release: (() => void) | undefined;
  const rnFetch = async (url: string, { signal, ...init }: RequestInit) => {
    const controller = new AbortController();
    const onAbort = () => controller.abort();
    if (signal?.aborted) controller.abort();
    else signal?.addEventListener('abort', onAbort, { once: true });
    try {
      if (gate) {
        await new Promise<void>((resolve, reject) => {
          const abort = () => reject(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
          if (signal?.aborted) return abort();
          signal?.addEventListener('abort', abort, { once: true });
          gate!.then(() => { signal?.removeEventListener('abort', abort); resolve(); });
        });
      }
      return await nativeFetch(url, { ...init, signal: controller.signal });
    } finally {
      signal?.removeEventListener('abort', onAbort);
    }
  };
  const { Agent } = load({}, { AbortController: OldAbortController, fetch: rnFetch });
  const agent = (options = {}) => new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: model.url, ...options });
  let text = '';
  for await (const part of agent().stream('hi')) text += part;
  expect(text).toBe('one two');
  for await (const event of agent().streamEvents('hi')) if (event) break;
  gate = new Promise<void>((resolve) => { release = resolve; });
  try {
    await expect(agent({ maxExecutionTime: 0.001 }).chat('hi')).rejects.toMatchObject({ code: 'TIME_LIMIT' });
    const caller = new OldAbortController();
    const run = agent().chat('hi', { signal: caller.signal });
    caller.abort();
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
  } finally {
    release?.();
  }
});

it('answers from a text in React Native, and leaves out a file', async () => {
  const warn = jest.fn();
  const { Agent } = load({ warn });
  const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: model.url, knowledge: ['The code of the door is 4711.', './notes.md'] });
  expect(await agent.chat('What is the code of the door?')).toBe('one two');
  expect(JSON.stringify(model.requests[model.requests.length - 1].body)).toContain('4711');
  expect(warn.mock.calls.flat().join()).toContain('files cannot be read here: ./notes.md');
});

it.each([{ web: true }, { skills: ['./skills'] }])('says that a feature needs a server: %j', async (option) => {
  const { Agent } = load();
  const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: model.url, ...option });
  await expect(agent.chat('hi')).rejects.toThrow(/needs Node\.js.*web page or a phone app.*on your server/);
});

it('is what package.json gives React Native', () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
  const [first] = Object.keys(pkg.exports['./mobile']);
  expect(first).toBe('react-native');
  expect(pkg.exports['./mobile'][first].default).toBe('./dist/mobile.native.js');
});

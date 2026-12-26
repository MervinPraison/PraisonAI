/**
 * The parts of tests/runtimes/native-app that need no phone. Its workflow takes an emulator and half an hour, so
 * what can be wrong in the app, its model server and the reader of the log has to show here.
 */
import { spawn, spawnSync, type ChildProcess } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as vm from 'vm';
import * as esbuild from 'esbuild';

const ROOT = path.resolve(__dirname, '..', '..', '..');
const APP = path.join(ROOT, 'tests', 'runtimes', 'native-app');
const { buildNativeEntry } = require('../../../scripts/native-entry.js');

const names = [...fs.readFileSync(path.join(APP, 'read-log.mjs'), 'utf8').match(/const CHECKS = \[(.*)\]/)![1].matchAll(/'([\w-]+)'/g)].map((match) => match[1]);
const good = [...names.map((name) => `I/ReactNativeJS( 1): PRAISON_CHECK ok ${name} 5ms`), 'I/ReactNativeJS( 1): PRAISON_CHECK done 0'];
const crash = 'E/AndroidRuntime( 1): Process: com.praisontest, PID: 1';

function read(lines: string[], seconds = 30) {
  const { status, stdout } = spawnSync(process.execPath, [path.join(APP, 'read-log.mjs'), String(seconds)], { input: lines.join('\n'), encoding: 'utf8' });
  return { status, problems: stdout.split('Not good:')[1] ?? '' };
}

describe('the reader of the log', () => {
  it('is content when every check ran and is ok', () => {
    expect(read(good)).toEqual({ status: 0, problems: '' });
  });

  it.each([
    ['a check that failed', good.map((line) => line.replace('ok tool 5ms', 'fail tool: x')), /tool: failed/],
    ['a check that did not run', good.filter((line) => !line.includes(' tool ')), /tool: did not run/],
    ['a count of failures', good.map((line) => line.replace('done 0', 'done 1')), /counted failures: 1/],
    ['a crash before completion', [...good.slice(0, -1), crash, good[good.length - 1]], /the app crashed/],
    ['a log without an end', good.slice(0, -1), /stopped before the app was done/],
    ['nothing', [], /answer: did not run/],
  ])('fails on %s', (_name, lines, problem) => {
    expect(read(lines)).toEqual({ status: 1, problems: expect.stringMatching(problem) });
  });

  it.each([['crashed', '30', `${crash}\n`], ['no end after', '1', 'x\n']])(
    'fails while the log goes on: %s', async (problem, seconds, input) => {
      const reader = spawn(process.execPath, [path.join(APP, 'read-log.mjs'), seconds]);
      let output = '';
      reader.stdout.on('data', (part) => { output += part; });
      reader.stdin.write(input);
      expect(await new Promise((resolve) => reader.on('close', resolve))).toBe(1);
      expect(output).toContain(problem);
    });
});

describe('the app, in Node', () => {
  let server: ChildProcess;
  afterAll(() => { server?.kill(); });

  it('gets every check right with the stand-in server', async () => {
    server = spawn(process.execPath, [path.join(APP, 'server.mjs'), '0'], { stdio: ['ignore', 'pipe', 'inherit'] });
    const address = await new Promise<string>((resolve) => server.stdout!.once('data', (part) => resolve(/http:\S+/.exec(String(part))![0])));

    const stubs: Record<string, string> = {
      react: 'export const useEffect = (run) => run(); export const useState = (value) => [value, () => {}]; export default { createElement() {} };',
      'react-native': 'export const Platform = { OS: "node", Version: 0, constants: { reactNativeVersion: { major: 0 } } }; export const Text = 0, ScrollView = 0;',
    };
    const { outputFiles: [{ text }] } = await esbuild.build({
      entryPoints: [path.join(APP, 'App.js')], bundle: true, write: false, format: 'cjs', platform: 'browser', external: ['praisonai/mobile'], loader: { '.js': 'jsx' },
      plugins: [{
        name: 'stubs',
        setup(build) {
          build.onResolve({ filter: /^react(-native)?$/ }, ({ path: name }) => ({ path: name, namespace: 'stub' }));
          build.onLoad({ filter: /.*/, namespace: 'stub' }, ({ path: name }) => ({ contents: stubs[name] }));
        },
      }],
    });

    // The built package, so that the app imports only what the file for React Native has.
    const entry = path.join(fs.mkdtempSync(path.join(require('os').tmpdir(), 'praison-app-')), 'mobile.native.js');
    await buildNativeEntry(entry, path.join(ROOT, 'src', 'mobile.ts'));

    const lines: string[] = [];
    await new Promise<void>((resolve) => {
      const log = (line: string) => {
        lines.push(line);
        if (/ done /.test(line)) resolve();
      };
      const globals: Record<string, unknown> = {
        console: { ...console, log, info() {}, warn() {}, error() {} }, process: { env: {} }, navigator: { product: 'ReactNative' },
        setTimeout, clearTimeout, setInterval, clearInterval, setImmediate, queueMicrotask, TextEncoder, AbortController, Headers, URL, URLSearchParams,
        // As in React Native: the whole answer, without a body to read from.
        fetch: async (url: string, init?: RequestInit) => {
          const response = await fetch(url.replace('http://127.0.0.1:8787', address), init);
          const body = await response.text();
          return { ok: response.ok, status: response.status, headers: response.headers, text: async () => body, json: async () => JSON.parse(body) };
        },
      };
      globals.global = globals.window = globals.self = globals;
      // The Promise of Hermes calls what `finally` got, also when that is no function.
      vm.runInNewContext(`Promise.prototype.finally = function (f) {
        return this.then((value) => Promise.resolve(f()).then(() => value), (error) => Promise.resolve(f()).then(() => { throw error; }));
      };`, globals);
      const run = (code: string, find: (name: string) => unknown) => {
        const module = { exports: {} as any };
        vm.runInNewContext(`(function (module, exports, require) {${code}\n})`, globals)(module, module.exports, find);
        return module.exports;
      };
      run(text, () => run(fs.readFileSync(entry, 'utf8'), require)).default();
    });
    fs.rmSync(path.dirname(entry), { recursive: true });

    expect(lines.slice(1).map((line) => line.replace(/ \d+ms$/, ''))).toEqual([...names.map((name) => `PRAISON_CHECK ok ${name}`), 'PRAISON_CHECK done 0']);
  }, 60_000);
});

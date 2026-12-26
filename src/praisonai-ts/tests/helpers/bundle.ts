/** Compiles TypeScript to one script that a child process runs: Node reads no TypeScript, and loading its compiler there is slow. */
import { buildSync } from 'esbuild';
import { spawn, type ChildProcess } from 'child_process';
import { join, resolve } from 'path';

const root = resolve(__dirname, '../..');

/** `source` is written as in a file of the package's folder, such as `require('./src/cli')`. */
export function bundle(source: string, outfile: string): string {
  buildSync({
    stdin: { contents: source, resolveDir: root }, outfile,
    bundle: true, platform: 'node', packages: 'external', logLevel: 'error', supported: { 'dynamic-import': false },
  });
  return outfile;
}

export interface Child {
  process: ChildProcess;
  /** What it printed so far, both streams. */
  readonly output: string;
  /** Settles once the text was printed; fails when the process ends before. */
  printed(text: string): Promise<void>;
  ended: Promise<{ code: number | null; signal: NodeJS.Signals | null; out: string; err: string }>;
}

/** Start a bundled script. */
export function startScript(script: string, args: string[], env: Record<string, string>): Child {
  const child = spawn(process.execPath, [script, ...args], { env: { PATH: process.env.PATH!, NODE_PATH: join(root, 'node_modules'), ...env } });
  let out = '';
  let err = '';
  child.stdout.setEncoding('utf8').on('data', (text) => { out += text; });
  child.stderr.setEncoding('utf8').on('data', (text) => { err += text; });
  const ended = new Promise<{ code: number | null; signal: NodeJS.Signals | null; out: string; err: string }>((done, fail) => {
    child.on('error', fail);
    child.on('close', (code, signal) => done({ code, signal, out, err }));
  });
  return {
    process: child,
    get output() { return out + err; },
    printed: (text) => new Promise((done, fail) => {
      const look = () => { if ((out + err).includes(text)) done(); };
      child.stdout.on('data', look);
      child.stderr.on('data', look);
      void ended.then(() => fail(new Error(`It ended without printing "${text}": ${out}${err}`)), fail);
      look();
    }),
    ended,
  };
}

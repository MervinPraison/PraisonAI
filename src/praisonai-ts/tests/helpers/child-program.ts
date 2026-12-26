/**
 * Programs in processes of their own, for tests that kill one and look at what it left.
 *
 * The sources are translated once, file by file: a program then loads what a user's would,
 * in 0.2 seconds instead of the 4 that the TypeScript compiler takes to start.
 */
import { spawn, type ChildProcess } from 'child_process';
import { mkdtempSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import { join, resolve } from 'path';
import { buildSync } from 'esbuild';

const root = resolve(__dirname, '../..');

export interface Program {
  child: ChildProcess;
  /** Resolves with the first line that begins with `word`, without it; rejects when the program ends before. */
  says(word: string): Promise<string>;
  /** What it printed, once it has ended in any way. */
  ended: Promise<{ code: number | null; signal: string | null; out: string; err: string }>;
  /** End it as a crash does, and wait until it is gone. */
  kill(): Promise<void>;
}

export interface Programs {
  /** Run `script`, a CommonJS text in which `sdk('runtime/journal')` loads that file of `src`. */
  start(script: string, env?: Record<string, string>): Program;
  /** Stop what still runs, and remove the files. */
  close(): Promise<void>;
}

export function childPrograms(): Programs {
  const dir = mkdtempSync(join(tmpdir(), 'praisonai-child-'));
  const files = (readdirSync(join(root, 'src'), { recursive: true }) as string[]).filter((name) => /\.ts$/.test(name) && !/\.d\.ts$/.test(name));
  buildSync({
    entryPoints: files.map((name) => join(root, 'src', name)), outbase: join(root, 'src'), outdir: join(dir, 'src'),
    format: 'cjs', platform: 'node', target: 'node18', logLevel: 'error', tsconfigRaw: {},
    // As tsc writes it: `import('./x')` without an ending is for require() only.
    supported: { 'dynamic-import': false },
  });
  // `version.ts` reads it.
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name: 'praisonai', version: '0.0.0' }));
  symlinkSync(join(root, 'node_modules'), join(dir, 'node_modules'), 'junction');
  const running = new Set<Program>();
  let count = 0;

  return {
    start(script, env = {}) {
      const file = join(dir, `program-${++count}.js`);
      writeFileSync(file, `const sdk = (name) => require(${JSON.stringify(join(dir, 'src'))} + '/' + name + '.js');\n${script}`);
      const child = spawn(process.execPath, [file], {
        cwd: dir, stdio: ['ignore', 'pipe', 'pipe'],
        env: {
          PATH: process.env.PATH, HOME: dir, OPENAI_API_KEY: 'sk-dummy', PRAISONAI_PARITY_SILENT: '1', PRAISONAI_INSTRUCTION_FILES: 'false', NODE_NO_WARNINGS: '1', ...env,
        },
      });
      let out = '';
      let err = '';
      const heard = new Set<() => void>();
      child.stdout!.on('data', (text) => { out += text; heard.forEach((look) => look()); });
      child.stderr!.on('data', (text) => { err += text; });
      const ended = new Promise<Awaited<Program['ended']>>((done, fail) => {
        child.on('error', fail);
        child.on('close', (code, signal) => done({ code, signal, out, err }));
      });
      const program: Program = {
        child,
        ended,
        says: (word) => new Promise((done, fail) => {
          const look = () => {
            const line = out.split('\n').slice(0, -1).find((one) => one.startsWith(word));
            if (line === undefined) return;
            heard.delete(look);
            done(line.slice(word.length).trim());
          };
          heard.add(look);
          look();
          void ended.then(({ code, signal }) => fail(new Error(`The program ended (${code ?? signal}) and did not say "${word}".\n${out}\n${err}`)));
        }),
        async kill() {
          child.kill('SIGKILL');
          await ended;
        },
      };
      running.add(program);
      void ended.then(() => running.delete(program));
      return program;
    },
    async close() {
      await Promise.all([...running].map((program) => program.kill()));
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

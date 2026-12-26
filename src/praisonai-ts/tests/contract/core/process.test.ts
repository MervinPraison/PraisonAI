/** A script that uses an agent must end by itself, with nothing left unhandled. */
import { fork } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { buildSync } from 'esbuild';
import { contractCase, lastUserText, type CaseContext } from './support';

const root = path.resolve(__dirname, '../../..');

interface Report { finishedAt: number; exitedAt: number; code: number | null; unhandled: string[]; refused: string[] }
let report: Promise<Report> | undefined;

async function runChild({ serve }: CaseContext): Promise<Report> {
  const server = await serve(({ body, toolMessages, toolNames }) => {
    const text = lastUserText(body);
    if (text === 'fail') return { status: 400 };
    if (text === 'cut') return { text: 'one two three', cutAfter: 1 };
    if (text === 'wait') return { hang: true };
    if (text === 'use the tool' && !toolMessages.length) return { tools: [{ name: toolNames[0], args: { q: 'x' } }] };
    return { text: 'fine thanks' };
  });
  const dir = mkdtempSync(path.join(tmpdir(), 'praisonai-contract-'));
  try {
    const outfile = path.join(dir, 'child.js');
    buildSync({
      entryPoints: [path.join(__dirname, 'process-child.ts')],
      outfile, bundle: true, platform: 'node', packages: 'external', logLevel: 'error',
    });
    const child = fork(outfile, [], {
      cwd: dir,
      execArgv: [],
      silent: true,
      env: {
        PATH: process.env.PATH, HOME: dir, NODE_PATH: path.join(root, 'node_modules'),
        MODEL_URL: server.url, OPENAI_API_KEY: 'k', PRAISONAI_TELEMETRY: 'false',
      },
    });
    let stderr = '';
    child.stderr!.on('data', (text) => (stderr += text));
    return await new Promise<Report>((resolve, reject) => {
      let message: any;
      const tooLong = setTimeout(() => {
        child.kill('SIGKILL');
        if (message) resolve({ ...message, exitedAt: Infinity, code: null });
      }, 50_000);
      child.on('message', (m) => (message = m));
      child.on('exit', (code) => {
        clearTimeout(tooLong);
        if (message) resolve({ ...message, exitedAt: Date.now(), code });
        else reject(new Error(`The child script did not finish: ${stderr.slice(0, 2000)}`));
      });
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

contractCase('A script ends by itself after its last run', async (context) => {
  const { code, exitedAt, finishedAt, refused } = await (report ??= runChild(context));
  expect({ code, refused }).toEqual({ code: 0, refused: [] });
  // Something left behind, as the time limit of its tool, would hold it for 20 seconds or more.
  expect(exitedAt - finishedAt).toBeLessThan(10_000);
});

contractCase('No promise is left unhandled', async (context) => {
  expect((await (report ??= runChild(context))).unhandled).toEqual([]);
});

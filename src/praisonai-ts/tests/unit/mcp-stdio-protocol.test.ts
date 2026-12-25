import { afterAll, beforeAll, describe, expect, it } from '@jest/globals';
import { execFile } from 'child_process';
import { mkdtempSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join, resolve } from 'path';
import { buildSync } from 'esbuild';

const root = resolve(__dirname, '../..');
const fixtures = resolve(__dirname, '../fixtures/mcp');

describe('MCPClient stdio protocol with an SDK server', () => {
  let dir: string;
  let script: string;
  const started = new Map<string, ReturnType<typeof run>>();

  // Isolate legacy uncaught JSON parsing errors and supervise stuck handshakes.
  const run = (scenario: string) => new Promise<{ error: Error | null; stderr: string }>(done => {
    execFile(process.execPath, [script, scenario], {
      timeout: 20000, encoding: 'utf-8', env: { ...process.env, NODE_PATH: join(root, 'node_modules') },
    }, (error, _stdout, stderr) => done({ error, stderr }));
  });

  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), 'praison-mcp-client-'));
    script = join(dir, 'client.js');
    // Compile once, instead of loading the TypeScript compiler in every child process.
    buildSync({
      entryPoints: [join(fixtures, 'stdio-client-check.cjs')], outfile: script,
      bundle: true, platform: 'node', packages: 'external', logLevel: 'error',
      supported: { 'dynamic-import': false }, define: { __dirname: JSON.stringify(fixtures) },
    });
    // These wait over a second for a slow server, so they do that while the others run.
    for (const scenario of ['handshake-disconnect', 'request-long']) started.set(scenario, run(scenario));
  });
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  it.each(['handshake', 'result', 'concurrent', 'large', 'error', 'environment', 'startup-close', 'handshake-disconnect', 'early-disconnect', 'request-long', 'request-timeout', 'discovery-timeout', 'no-tools'])('supports %s across a real child process', async scenario => {
    const { error, stderr } = await (started.get(scenario) ?? run(scenario));
    expect({ error, stderr: stderr.slice(-1500) }).toEqual({ error: null, stderr: '' });
  }, 25000);
});

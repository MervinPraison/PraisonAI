/** A finished program ends by itself, without losing what background timers would have written. */
import { afterAll, beforeAll, describe, expect, it } from '@jest/globals';
import { spawn } from 'child_process';
import { randomUUID } from 'crypto';
import { mkdtemp, readFile, rm } from 'fs/promises';
import { createServer, type Server } from 'http';
import type { AddressInfo } from 'net';
import { tmpdir } from 'os';
import { join, resolve } from 'path';
import { buildSync } from 'esbuild';

const root = resolve(__dirname, '../../..');
let dir: string;

/**
 * A program that something holds up lives on for a minute, or for ever: autosave waits 60 seconds, and an
 * interval has no end. So 10 seconds tell the two apart, however slow the machine is.
 */
const SOON_MS = 10_000;

/** Counts the timers that would keep the program running. One that was unref'd is not among them. */
const LAST_LINE = `process.stdout.write('READY ' + process.getActiveResourcesInfo().filter(kind => kind === 'Timeout').length);`;

/** Run a script. `timers` still hold it up after its last line, and it ends `exitMs` after that. */
function run(script: string, env: Record<string, string> = {}): Promise<{ code: number | null; timers: number; exitMs: number; stderr: string }> {
  // Compile here with esbuild: loading the TypeScript compiler in every child takes far longer than the script.
  const outfile = join(dir, `${randomUUID()}.js`);
  buildSync({
    stdin: { contents: `${script}\n${LAST_LINE}`, resolveDir: root }, outfile,
    bundle: true, platform: 'node', packages: 'external', logLevel: 'error', supported: { 'dynamic-import': false },
  });
  return new Promise((done, fail) => {
    const child = spawn(process.execPath, [outfile], {
      cwd: root, env: { PATH: process.env.PATH, NODE_PATH: join(root, 'node_modules'), ...env },
    });
    let ready = 0;
    let stdout = '';
    let stderr = '';
    let kill: ReturnType<typeof setTimeout> | undefined;
    child.stderr.on('data', data => { stderr += data; });
    child.stdout.on('data', data => {
      stdout += data;
      ready = Date.now();
      kill = setTimeout(() => child.kill('SIGKILL'), 2 * SOON_MS);
    });
    child.on('error', fail);
    // Not 'exit', which can come before the last output.
    child.on('close', code => {
      clearTimeout(kill);
      done({ code, timers: Number(stdout.split('READY ')[1]), exitMs: Date.now() - ready, stderr });
    });
  });
}

describe('a finished program ends by itself', () => {
  let server: Server;
  let url: string;
  const bodies: any[] = [];

  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), 'praison-exit-'));
    server = createServer((req, res) => {
      let body = '';
      req.on('data', chunk => { body += chunk; });
      const json = req.headers['content-type'] === 'application/json';
      req.on('end', () => { bodies.push(json ? JSON.parse(body) : { url: req.url, text: body }); res.end('{}'); });
    });
    await new Promise<void>(ready => server.listen(0, '127.0.0.1', ready));
    url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/`;
  });
  afterAll(async () => {
    server.closeAllConnections();
    await new Promise(done => server.close(done));
    await rm(dir, { recursive: true, force: true });
  });

  it('after getTelemetry(), monitors and integrations', async () => {
    const result = await run(`
      const t = require('./src/telemetry');
      t.getTelemetry().trackFeatureUsage('x');
      new t.PerformanceMonitor({ autoCollect: true, collectInterval: 1000 });
      t.createTelemetryIntegration();`);
    expect(result).toMatchObject({ code: 0, timers: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(SOON_MS);
  }, 60_000);

  it('and still sends the telemetry it had buffered', async () => {
    const result = await run(`
      const t = require('./src/telemetry');
      new t.TelemetryCollector({ enabled: true, endpoint: process.env.URL }).track('collected');
      const hub = t.createTelemetryIntegration({ sinks: [t.createHTTPSink(process.env.URL)] });
      hub.event('integrated');`, { URL: url });
    expect(result).toMatchObject({ code: 0, timers: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(SOON_MS);
    expect(bodies.map(body => (body.events ?? body.records)[0].name).sort()).toEqual(['collected', 'integrated']);
  }, 60_000);

  it('and still sends the Langfuse spans it had queued', async () => {
    bodies.length = 0;
    const result = await run(`
      const { createLangfuseObservability } = require('./src/integrations/observability');
      const provider = createLangfuseObservability({ publicKey: 'p', secretKey: 's', baseUrl: process.env.URL });
      provider.endSpan(provider.startSpan('step'));`, { URL: url });
    expect(result).toMatchObject({ code: 0, timers: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(SOON_MS);
    expect(bodies.splice(0)).toEqual([{ url: '/api/public/otel/v1/traces', text: expect.stringContaining('step') }]);
  }, 60_000);

  it('and still saves sessions waiting for an autosave', async () => {
    const file = join(dir, 'sessions.json');
    const result = await run(`
      const { FileSessionStore, createStoredSession } = require('./src/session/store');
      const store = new FileSessionStore(process.env.FILE, { autoSaveInterval: 60000 });
      store.set({ ...createStoredSession({ n: 1 }), id: 's1' });`, { FILE: file });
    expect(result).toMatchObject({ code: 0, timers: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(SOON_MS);
    expect(JSON.parse(await readFile(file, 'utf-8'))).toMatchObject([{ id: 's1', data: { n: 1 } }]);
  }, 60_000);

  it('even when that last save fails', async () => {
    const result = await run(`
      const { FileSessionStore, createStoredSession } = require('./src/session/store');
      const store = new FileSessionStore(process.env.FILE, { autoSaveInterval: 60000 });
      store.set(createStoredSession());`, { FILE: join(dir, 'missing', 'sessions.json') });
    expect(result).toMatchObject({ code: 0, timers: 0 });
    expect(result.exitMs).toBeLessThan(SOON_MS);
  }, 60_000);

  const late = (event: string) => `
      const { FileSessionStore, createStoredSession } = require('./src/session/store');
      const t = require('./src/telemetry');
      const store = new FileSessionStore(process.env.FILE, { autoSaveInterval: 60000 });
      const collector = new t.TelemetryCollector({ enabled: true, endpoint: process.env.URL });
      const hub = t.createTelemetryIntegration({ sinks: [t.createHTTPSink(process.env.URL)] });
      const add = (id) => { store.set({ ...createStoredSession(), id }); collector.track(id); hub.event(id); };
      ${event}`;
  const names = () => bodies.splice(0).flatMap(body => body.events ?? body.records).map(entry => entry.name).sort();

  it.each([
    ['while the last save runs', `add('early'); process.once('beforeExit', () => setTimeout(add, 100, 'late'));`, ['early', 'late']],
    ['by a beforeExit listener', `process.once('beforeExit', () => add('late'));`, ['late']],
    ['by a beforeExit listener that awaits first', `process.once('beforeExit', async () => {
      for (let i = 0; i < 20; i++) await null;
      add('late');
    });`, ['late']],
  ])('and still saves what is added %s', async (_name, event, ids) => {
    names();
    const file = join(dir, `${randomUUID()}.json`);
    const result = await run(late(event), { FILE: file, URL: url });
    expect(result).toMatchObject({ code: 0, timers: 0, stderr: '' });
    expect(JSON.parse(await readFile(file, 'utf-8')).map((session: any) => session.id)).toEqual(ids);
    expect(names()).toEqual(ids.flatMap(id => [id, id]));
  }, 60_000);

  it('even when sending a record makes a new one', async () => {
    const result = await run(`
      const hub = require('./src/telemetry').createTelemetryIntegration();
      const send = async () => { await new Promise(done => setTimeout(done, 5)); hub.metric('sent', 1); };
      hub.addSink({ name: 'counting', type: 'custom', send });
      hub.event('first');`);
    expect(result).toMatchObject({ code: 0, timers: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(SOON_MS);
  }, 60_000);

  const countRuns = `
      let runs = 0;
      process.prependListener('beforeExit', () => { runs++; });
      process.on('exit', () => process.stderr.write(String(runs)));`;

  it('without a second beforeExit when there is nothing to save', async () => {
    const result = await run(late(countRuns), { FILE: join(dir, 'clean.json'), URL: url });
    expect(result).toMatchObject({ code: 0, timers: 0, stderr: '1' });
    expect(result.exitMs).toBeLessThan(SOON_MS);
  }, 60_000);

  it('even when a store and telemetry keep changing each other', async () => {
    const result = await run(late(`${countRuns}
      let n = 0;
      hub.addSink({ name: 'store', type: 'custom', send: async () => { await null; add('again' + n++); } });
      hub.event('first');`), { FILE: join(dir, 'cycle.json'), URL: url });
    expect(result).toMatchObject({ code: 0, timers: 0 });
    expect(Number(result.stderr)).toBeLessThanOrEqual(11);
    expect(result.exitMs).toBeLessThan(SOON_MS);
  }, 60_000);

  it('and leaves process.exit() to a listener that calls it after an await', async () => {
    const file = join(dir, 'exit.json');
    const result = await run(late(`
      hub.addSink({ name: 'sync', type: 'custom', send: async records => { process.stderr.write(records[0].name); } });
      hub.event('sent');
      process.once('beforeExit', async () => { await null; store.set(createStoredSession()); process.exit(4); });`),
      { FILE: file, URL: url });
    expect(result).toMatchObject({ code: 4, timers: 0, stderr: 'sent' });
    await expect(readFile(file)).rejects.toMatchObject({ code: 'ENOENT' });
  }, 60_000);
});

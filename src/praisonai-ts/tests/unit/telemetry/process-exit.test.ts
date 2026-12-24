/** A finished program ends by itself, without losing what background timers would have written. */
import { afterAll, beforeAll, describe, expect, it } from '@jest/globals';
import { spawn } from 'child_process';
import { mkdtemp, readFile, rm } from 'fs/promises';
import { createServer, type Server } from 'http';
import type { AddressInfo } from 'net';
import { tmpdir } from 'os';
import { join, resolve } from 'path';

const root = resolve(__dirname, '../../..');

/** Run a script and return how long it took to end after its last line. */
function run(script: string, env: Record<string, string> = {}): Promise<{ code: number | null; exitMs: number; stderr: string }> {
  return new Promise((done, fail) => {
    const child = spawn(process.execPath, [
      '-r', 'ts-node/register/transpile-only', '-e', `${script}\nprocess.stdout.write('READY');`,
    ], { cwd: root, env: { PATH: process.env.PATH, ...env } });
    let ready = 0;
    let stderr = '';
    let kill: ReturnType<typeof setTimeout> | undefined;
    child.stderr.on('data', data => { stderr += data; });
    child.stdout.on('data', () => {
      ready = Date.now();
      kill = setTimeout(() => child.kill('SIGKILL'), 4000);
    });
    child.on('error', fail);
    child.on('exit', code => {
      clearTimeout(kill);
      done({ code, exitMs: Date.now() - ready, stderr });
    });
  });
}

describe('a finished program ends by itself', () => {
  let dir: string;
  let server: Server;
  let url: string;
  const bodies: any[] = [];

  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), 'praison-exit-'));
    server = createServer((req, res) => {
      let body = '';
      req.on('data', chunk => { body += chunk; });
      req.on('end', () => { bodies.push(JSON.parse(body)); res.end('{}'); });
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
    expect(result).toMatchObject({ code: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(1000);
  }, 15000);

  it('and still sends the telemetry it had buffered', async () => {
    const result = await run(`
      const t = require('./src/telemetry');
      new t.TelemetryCollector({ enabled: true, endpoint: process.env.URL }).track('collected');
      const hub = t.createTelemetryIntegration({ sinks: [t.createHTTPSink(process.env.URL)] });
      hub.event('integrated');`, { URL: url });
    expect(result).toMatchObject({ code: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(1000);
    expect(bodies.map(body => (body.events ?? body.records)[0].name).sort()).toEqual(['collected', 'integrated']);
  }, 15000);

  it('and still saves sessions waiting for an autosave', async () => {
    const file = join(dir, 'sessions.json');
    const result = await run(`
      const { FileSessionStore, createStoredSession } = require('./src/session/store');
      const store = new FileSessionStore(process.env.FILE, { autoSaveInterval: 60000 });
      store.set({ ...createStoredSession({ n: 1 }), id: 's1' });`, { FILE: file });
    expect(result).toMatchObject({ code: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(1000);
    expect(JSON.parse(await readFile(file, 'utf-8'))).toMatchObject([{ id: 's1', data: { n: 1 } }]);
  }, 15000);

  it('even when that last save fails', async () => {
    const result = await run(`
      const { FileSessionStore, createStoredSession } = require('./src/session/store');
      const store = new FileSessionStore(process.env.FILE, { autoSaveInterval: 60000 });
      store.set(createStoredSession());`, { FILE: join(dir, 'missing', 'sessions.json') });
    expect(result.code).toBe(0);
    expect(result.exitMs).toBeLessThan(1000);
  }, 15000);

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
  ])('and still saves what is added %s', async (_name, event, ids) => {
    names();
    const file = join(dir, `${ids.length}.json`);
    const result = await run(late(event), { FILE: file, URL: url });
    expect(result).toMatchObject({ code: 0, stderr: '' });
    expect(JSON.parse(await readFile(file, 'utf-8')).map((session: any) => session.id)).toEqual(ids);
    expect(names()).toEqual(ids.flatMap(id => [id, id]));
  }, 15000);

  it('even when sending a record makes a new one', async () => {
    const result = await run(`
      const hub = require('./src/telemetry').createTelemetryIntegration();
      const send = async () => { await new Promise(done => setTimeout(done, 5)); hub.metric('sent', 1); };
      hub.addSink({ name: 'counting', type: 'custom', send });
      hub.event('first');`);
    expect(result).toMatchObject({ code: 0, stderr: '' });
    expect(result.exitMs).toBeLessThan(2000);
  }, 15000);
});

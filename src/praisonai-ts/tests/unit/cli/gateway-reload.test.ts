/** `gateway start` uses the file again when it is saved, and on SIGHUP. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startPlatformApi, type PlatformApi } from '../../helpers/platform-api';
import { runCli } from '../../helpers/run-cli';

const env = { ...process.env };
let folder: string;
let file: string;
let api: PlatformApi;
const lines = (stream: 'log' | 'error'): string[] => ((console[stream] as unknown as jest.SpyInstance).mock?.calls ?? []).map((call) => call.join(' '));
const line = async (stream: 'log' | 'error', text: string, count = 1) => {
  for (const end = Date.now() + 8000; lines(stream).filter((one) => one.includes(text)).length < count;) {
    if (Date.now() > end) throw new Error(`no line with ${text}: ${[...lines('log'), ...lines('error')].join('\n')}`);
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};
const yaml = (word: string, token = '111:aaaaaaaaaaaa', more = '') => `
gateway: {port: 0}
agents:
  helper: {instructions: ${word}}
channels:
  tg: {platform: telegram, token: "${token}", api_url: "${api.url}", allowed_users: 9}
${more}`;
const save = (text: string) => fs.writeFileSync(file, text);

beforeEach(async () => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'gateway-start-'));
  for (const name of Object.keys(process.env)) if (/^(TELEGRAM|GATEWAY)_/.test(name)) delete process.env[name];
  process.env.PRAISONAI_HOME = folder;
  file = path.join(folder, 'gateway.yaml');
  api = await startPlatformApi(async ({ path: p }) => {
    if (p.includes('/silent')) return new Promise(() => undefined);
    if (p.includes('getMe')) return { ok: true, result: { id: 1, username: 'test_bot' } };
    await new Promise((resolve) => setTimeout(resolve, 10));
    return { ok: true, result: [] };
  });
});
afterEach(async () => {
  process.env = { ...env };
  await api.close();
  fs.rmSync(folder, { recursive: true, force: true });
});

it('uses a file that was saved, says what is wrong with a broken one, and what needs a restart', async () => {
  save(yaml('one', undefined, 'rooms: {a: 1}\n'));
  const running = runCli('gateway', 'start', '--config', file);
  await line('log', 'Press Ctrl+C');
  save(yaml('two', '222:bbbbbbbbbbbb', 'rooms: {a: 1}\nschedules: {b: 1}\n'));
  await line('log', 'Reloaded gateway.yaml: agents.helper, channels.tg');
  expect(api.to('222').length).toBeGreaterThan(0);
  save('agents:\n  helper:\n    model: x\n333:cccccccccccc');
  await line('error', 'gateway.yaml was not reloaded, the gateway runs on as before: ');
  save(yaml('two', '222:bbbbbbbbbbbb'));
  await line('log', 'gateway.yaml has nothing new.');
  save(yaml('three', '222:bbbbbbbbbbbb').replace('port: 0', 'port: 7777'));
  await line('error', 'Not all of gateway.yaml is in use: Restart the gateway to use the new gateway.port.');
  const url = /running at (\S+)/.exec(lines('log').join('\n'))![1];
  expect((await (await fetch(`${url}/health`)).json()).reload).toMatchObject({ watcher: 'active', last_result: 'failed', changed_paths: ['agents.helper.instructions'] });
  process.emit('SIGTERM');
  const { code, out, err } = await running;
  expect(code).toBe(0);
  // What was said at the start is not said again.
  expect(err.match(/Note: .*/g)).toEqual([expect.stringContaining('rooms has no effect'), expect.stringContaining('schedules has no effect')]);
  expect(out + err).not.toMatch(/aaaa|bbbb|cccc/);
  expect(process.listenerCount('SIGHUP')).toBe(0);
});

it('reloads on SIGHUP, also with --no-watch, and keeps the JSON on standard output whole', async () => {
  save(yaml('one'));
  const running = runCli('gateway', 'start', '--no-watch', '--json', '--config', file);
  await line('log', '"success":true');
  save(yaml('two'));
  process.emit('SIGHUP');
  await line('error', 'Reloaded gateway.yaml: agents.helper');
  process.emit('SIGHUP');
  await line('error', 'gateway.yaml has nothing new.');
  process.emit('SIGTERM');
  const { json } = await running;
  expect(json).toMatchObject({ success: true, channels: { tg: true } });
});

it('does not look with --no-watch, and leaves no listener after a start that failed', async () => {
  save(yaml('one'));
  const running = runCli('gateway', 'start', '--no-watch', '--config', file);
  await line('log', 'Press Ctrl+C');
  save(yaml('two'));
  await new Promise((resolve) => setTimeout(resolve, 900));
  process.emit('SIGTERM');
  expect((await running).out).not.toContain('Reloaded');

  const port = new URL(api.url).port; // In use.
  expect((await runCli('gateway', 'start', '--config', file, '--port', port)).err).toContain('EADDRINUSE');
  expect(process.listenerCount('SIGHUP')).toBe(0);
});

it('stops at once while a platform does not answer', async () => {
  save(yaml('one').replace(api.url, `${api.url}/silent`));
  const running = runCli('gateway', 'start', '--config', file);
  await api.waitFor('/silent');
  process.emit('SIGINT');
  const { code, out } = await running;
  expect([code, out]).toEqual([0, '']);
  expect(process.listenerCount('SIGHUP')).toBe(0);
});

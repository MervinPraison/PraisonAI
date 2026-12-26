/** Work that nobody waits for: when it fails, the program goes on. */
import http from 'http';
import type { AddressInfo } from 'net';
import { CheckpointManager, MemoryCheckpointStorage } from '../../../src/cli/features/checkpoints';
import { N8NIntegration } from '../../../src/cli/features/n8n-integration';
import { reportUnhandledRejections } from '../../helpers/unhandled-rejections';

let logged: jest.SpyInstance;
beforeEach(() => { logged = jest.spyOn(console, 'error').mockImplementation(() => undefined); });
afterEach(() => { jest.restoreAllMocks(); });

it('the automatic checkpoint is tried again when it could not be saved', async () => {
  const storage = new MemoryCheckpointStorage();
  const save = jest.spyOn(storage, 'save').mockRejectedValueOnce(new Error('disk full'));
  const manager = new CheckpointManager({ autoSave: true, autoSaveInterval: 1000, storage });
  jest.useFakeTimers();
  try {
    manager.startAutoSave();
    await jest.advanceTimersByTimeAsync(2000);
  } finally {
    manager.stopAutoSave();
    jest.useRealTimers();
  }
  await reportUnhandledRejections();
  expect(save).toHaveBeenCalledTimes(2);
  expect(await manager.list()).toHaveLength(1);
  expect(logged.mock.calls.flat().join('\n')).toContain('disk full');
});

it.each([
  ['is no JSON', () => { const circular: any = {}; circular.self = circular; return circular; }],
  ['never came, and there is no reason', () => Promise.reject()],
])('the n8n listener answers 500 when the result %s', async (_what, handler) => {
  jest.spyOn(console, 'log').mockImplementation(() => undefined);
  const create = jest.spyOn(http, 'createServer');
  const listener = await new N8NIntegration().createWebhookListener(0, async () => handler());
  const server = create.mock.results[0].value as import('http').Server;
  try {
    if (!server.listening) await new Promise((resolve) => server.once('listening', resolve));
    const response = await fetch(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, {
      method: 'POST', body: '{}', signal: AbortSignal.timeout(2000),
    });
    expect(response.status).toBe(500);
    expect(await response.json()).toHaveProperty('error');
    await reportUnhandledRejections();
  } finally {
    listener.close();
    server.closeAllConnections();
  }
});

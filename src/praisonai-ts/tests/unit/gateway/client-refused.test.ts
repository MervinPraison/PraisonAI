/** src/gateway/client.ts with a WebSocket that behaves as the one of Node 22.4 to 22.20. */
import { GatewayClient } from '../../../src/gateway/client';

/** Fires `error` when the connection is refused, and nothing after it. */
class RefusedWithoutClose {
  static opened = 0;
  readyState = 0;
  onerror?: () => void;
  constructor(readonly url: string) {
    RefusedWithoutClose.opened++;
    setTimeout(() => {
      this.readyState = 3;
      this.onerror?.();
    }, 1);
  }
  close() {}
}

const original = (globalThis as any).WebSocket;
afterEach(() => {
  (globalThis as any).WebSocket = original;
});

it('a refused connection fails at once, also when no close event follows', async () => {
  (globalThis as any).WebSocket = RefusedWithoutClose;
  const client = new GatewayClient({ url: 'ws://127.0.0.1:1', agentId: 'a' });
  await expect(client.connect()).rejects.toThrow('closed the connection (1006)');
  expect(RefusedWithoutClose.opened).toBe(1);
}, 3000);

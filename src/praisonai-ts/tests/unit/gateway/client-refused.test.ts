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

it('connects again once when an error comes before the close event', async () => {
  const sockets: any[] = [];
  (globalThis as any).WebSocket = class {
    readyState = 1;
    onopen?: () => void;
    onmessage?: (event: { data: string }) => void;
    constructor() {
      sockets.push(this);
      setTimeout(() => this.onopen?.(), 1);
    }
    send() { this.onmessage?.({ data: JSON.stringify({ type: 'hello_ok', session_id: 's', cursor: 0 }) }); }
    close() {}
  };
  const client = new GatewayClient({ url: 'ws://127.0.0.1:1', agentId: 'a' });
  const again = jest.spyOn(client as any, 'reconnect');
  await client.connect();
  sockets[0].readyState = 3;
  sockets[0].onerror();
  sockets[0].onclose({ code: 1006 });
  expect(again).toHaveBeenCalledTimes(1);
  await client.close();
}, 3000);

it('a refused connection fails at once, also when no close event follows', async () => {
  (globalThis as any).WebSocket = RefusedWithoutClose;
  const client = new GatewayClient({ url: 'ws://127.0.0.1:1', agentId: 'a' });
  await expect(client.connect()).rejects.toThrow('closed the connection (1006)');
  expect(RefusedWithoutClose.opened).toBe(1);
}, 3000);

/** src/bots/socket.ts with a WebSocket that behaves as the one of a certain Node version. */
import { runSocket } from '../../../src/bots/socket';

/** Fires `error` when the connection is refused, and nothing after it: Node 22.4 to 22.20. */
class RefusedWithoutClose {
  readyState = 0;
  onerror?: () => void;
  constructor(readonly url: string) {
    setTimeout(() => {
      this.readyState = 3;
      this.onerror?.();
    }, 1);
  }
  close() {}
}

/** An error on an open connection, with the close code after it. */
class ErrorThenClose {
  readyState = 1;
  onerror?: () => void;
  onclose?: (event: { code: number }) => void;
  constructor(readonly url: string) {
    setTimeout(() => {
      this.onerror?.();
      this.readyState = 3;
      this.onclose?.({ code: 4004 });
    }, 1);
  }
  close() {}
}

const original = (globalThis as any).WebSocket;
afterEach(() => {
  (globalThis as any).WebSocket = original;
});

it.each([
  ['a refused connection has ended, also when no close event follows', RefusedWithoutClose, 1006],
  ['the code of the close event counts when the connection was open', ErrorThenClose, 4004],
])('%s', async (_name, WebSocket, code) => {
  (globalThis as any).WebSocket = WebSocket;
  await expect(runSocket('The test', 'ws://127.0.0.1:1', new AbortController().signal, () => undefined)).resolves.toBe(code);
}, 3000);

/**
 * The WebSocket connection a platform sends its events over (Discord, Slack),
 * kept open until the bot stops.
 */
import { optionalImport } from '../utils/optional-import';

export interface BotSocket {
  send(message: unknown): void;
  /** Close it, and go on at once instead of waiting for the other side to agree. */
  end(code?: number): void;
}

/** How a connection ended. `fatal` means that connecting again cannot help. */
export interface SocketEnd {
  fatal?: Error;
  /** It worked for a while, so the next attempt need not wait long. */
  worked: boolean;
}

/** No first message within this time: connect again. */
const FIRST_MESSAGE_MS = 30_000;
const LONGEST_WAIT_MS = 30_000;

/** Wait, or stop waiting when `signal` fires. */
export function pause(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const done = () => {
      clearTimeout(timer);
      signal.removeEventListener('abort', done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal.addEventListener('abort', done);
  });
}

/** 0.5 s, 1 s, 2 s ... up to 30 s, spread out so that many bots do not return together. */
export function backoff(attempt: number): number {
  return Math.min(500 * 2 ** attempt, LONGEST_WAIT_MS) * (0.5 + Math.random() / 2);
}

/** A WebSocket: built into browsers and Node 22 and later; older versions need the `ws` package. */
export async function openWebSocket(neededBy: string, url: string): Promise<any> {
  if (typeof (globalThis as any).WebSocket === 'function') return new (globalThis as any).WebSocket(url);
  // @ts-ignore - optional dependency
  const ws: any = await optionalImport('ws', () => import('ws'), { neededBy: `${neededBy} on Node 20 and older` });
  return new (ws.default ?? ws.WebSocket)(url);
}

/** Open `url`, pass on every JSON message, and resolve with the close code once it is closed. */
export async function runSocket(
  neededBy: string, url: string, signal: AbortSignal, onMessage: (message: any, socket: BotSocket) => void,
): Promise<number> {
  const socket = await openWebSocket(neededBy, url);
  return new Promise<number>((resolve) => {
    const stop = () => own.end(1000);
    const finish = (code: number) => {
      clearTimeout(silent);
      signal.removeEventListener('abort', stop);
      socket.onmessage = null;
      resolve(code);
    };
    const own: BotSocket = {
      send: (message) => {
        if (socket.readyState === 1) socket.send(JSON.stringify(message));
      },
      end: (code = 4000) => {
        finish(code);
        try {
          socket.close(code);
        } catch {
          // It was closed already.
        }
      },
    };
    const silent = setTimeout(() => own.end(), FIRST_MESSAGE_MS);
    if (signal.aborted) return stop();
    signal.addEventListener('abort', stop);
    // No close event follows when the connection could not be opened, at least up to Node 22.20.
    socket.onerror = () => {
      if (socket.readyState !== 1) finish(1006);
    };
    socket.onclose = (event: { code?: number }) => finish(event?.code ?? 1006);
    socket.onmessage = (event: { data: unknown }) => {
      clearTimeout(silent);
      let message: unknown;
      try {
        message = JSON.parse(String(event.data));
      } catch {
        return;
      }
      onMessage(message, own);
    };
  });
}

/** Connect again and again until `signal` fires. Resolves with the reason when that cannot help any more. */
export async function keepConnected(connect: () => Promise<SocketEnd>, signal: AbortSignal): Promise<Error | undefined> {
  for (let attempt = 0; !signal.aborted; attempt++) {
    // Such as an address that is none, or `ws` that is not installed: the next attempt would fail as well.
    const end: SocketEnd = await connect().catch((fatal: Error) => ({ worked: false, fatal }));
    if (end.fatal) return end.fatal;
    if (end.worked) attempt = 0;
    await pause(backoff(attempt), signal);
  }
  return undefined;
}

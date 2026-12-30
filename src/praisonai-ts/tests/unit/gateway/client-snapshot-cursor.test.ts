/**
 * Regression tests for GatewayClient snapshot cursor adoption (#8681).
 *
 * Uses a real local WebSocketServer (no fake WebSocket globals) to verify
 * reconnect `since` advancement across Python-shaped `snapshot` frames.
 */
import { WebSocketServer, type WebSocket } from 'ws';
import { GatewayClient } from '../../../src/gateway/client';

import { Logger } from '../../../src/utils/logger';

interface TestServer {
  url: string;
  close: () => Promise<void>;
}

const startServer = (onConnection: (ws: WebSocket, index: number) => void): Promise<TestServer> =>
  new Promise((resolve) => {
    const wss = new WebSocketServer({ host: '127.0.0.1', port: 0 });
    let count = 0;
    wss.on('connection', (ws) => onConnection(ws, ++count));
    wss.on('listening', () => {
      const addr = wss.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      resolve({
        url: `ws://127.0.0.1:${port}/ws`,
        close: () =>
          new Promise<void>((done) => {
            for (const client of wss.clients) client.terminate();
            wss.close(() => done());
          }),
      });
    });
  });

const sendJson = (ws: WebSocket, frame: Record<string, unknown>) => ws.send(JSON.stringify(frame));

describe('GatewayClient snapshot cursor adoption (#8681)', () => {
  const servers: TestServer[] = [];
  const clients: GatewayClient[] = [];

  afterEach(async () => {
    clients.splice(0).forEach((c) => c.close());
    while (servers.length) {
      await servers.pop()!.close();
    }
  });

  it('adopts snapshot state.event_cursor so the next reconnect resumes from it and delivers queued sends', async () => {
    const hellos: Array<number | undefined> = [];
    const receivedMessages: string[] = [];
    let firstWs: WebSocket | undefined;
    let thirdWs: WebSocket | undefined;
    let freshPromise: Promise<string> | undefined;
    let client!: GatewayClient;

    let resolveFourthHello!: () => void;
    const fourthHello = new Promise<void>((r) => (resolveFourthHello = r));

    const srv = await startServer((ws, connNum) => {
      ws.on('message', (raw) => {
        const frame = JSON.parse(String(raw));
        if (frame.type === 'hello') {
          hellos.push(frame.since);
          if (connNum === 1) {
            firstWs = ws;
            sendJson(ws, { type: 'hello_ok', session_id: 's', resumed: false, cursor: 0 });
            return;
          }
          const resyncRequired = typeof frame.since === 'number' && frame.since < 3;
          sendJson(ws, {
            type: 'hello_ok',
            session_id: 's',
            resumed: true,
            cursor: connNum >= 4 ? 6 : 5,
            resync_required: resyncRequired,
          });
          if (connNum === 2) {
            sendJson(ws, {
              type: 'snapshot',
              state: { session_id: 's', event_cursor: 5, sequence: 5, messages: [] },
            });
            setTimeout(() => ws.terminate(), 20);
          } else if (connNum === 3) {
            thirdWs = ws;
          } else if (connNum === 4) {
            resolveFourthHello();
          }
          return;
        }
        if (frame.type === 'message') {
          receivedMessages.push(frame.content);
          sendJson(ws, {
            type: 'response',
            status: 'final',
            outcome: { status: 'ok' },
            request_id: frame.request_id,
            content: 'ok',
            cursor: 6,
          });
        }
      });
    });
    servers.push(srv);

    const seenFrames: Array<Record<string, any>> = [];
    client = new GatewayClient({
      url: srv.url,
      agentId: 'a',
      onFrame: (f) => {
        seenFrames.push(f);
        if (f.type === 'snapshot') {
          // Queue a fresh send while the second connection drops right after snapshot.
          setTimeout(() => {
            freshPromise = client.send('fresh');
          }, 40);
        }
      },
    });
    clients.push(client);

    await client.connect();
    sendJson(firstWs!, { type: 'token_stream', data: { content: 'x', cursor: 1 } });
    await new Promise((r) => setTimeout(r, 20));
    firstWs!.terminate();

    // Wait for queued fresh request to be created after snapshot and resolved on conn #3.
    const start = Date.now();
    while (!freshPromise && Date.now() - start < 5000) {
      await new Promise((r) => setTimeout(r, 20));
    }
    expect(freshPromise).toBeDefined();
    await expect(freshPromise!).resolves.toBe('ok');

    // Drop conn #3 after live cursor 6 to verify subsequent reconnect resumes at 6.
    thirdWs!.terminate();
    await fourthHello;

    expect(hellos).toEqual([undefined, 1, 5, 6]);
    expect(receivedMessages).toEqual(['fresh']);
    expect(seenFrames.some((f) => f.type === 'snapshot')).toBe(true);
  });

  it('isolates a snapshot callback that throws and still delivers the next reply', async () => {
    const callbackError = new Error('snapshot callback failed');
    const logged = jest.spyOn(Logger, 'error').mockResolvedValue(undefined);
    const srv = await startServer((ws) => {
      ws.on('message', (raw) => {
        const frame = JSON.parse(String(raw));
        if (frame.type === 'hello') {
          sendJson(ws, { type: 'hello_ok', session_id: 's', resumed: false, cursor: 0 });
        } else if (frame.type === 'message') {
          sendJson(ws, { type: 'snapshot', state: { session_id: 's', event_cursor: 1 } });
          sendJson(ws, {
            type: 'response', request_id: frame.request_id, cursor: 2,
            status: 'final', outcome: { status: 'ok' }, content: 'ok',
          });
        }
      });
    });
    servers.push(srv);
    const onFrame = jest.fn((event) => {
      if (event.type === 'snapshot') throw callbackError;
    });
    const client = new GatewayClient({ url: srv.url, agentId: 'a', onFrame });
    clients.push(client);
    try {
      await client.connect();
      await expect(client.send('question')).resolves.toBe('ok');
      expect(onFrame.mock.calls.map(([event]) => event.type)).toEqual(['snapshot', 'response']);
      expect(logged).toHaveBeenCalledWith('Gateway client: onFrame failed:', callbackError);
    } finally {
      logged.mockRestore();
    }
  });

  it('does not advance cursor on hello_ok alone when no snapshot arrives', async () => {
    const hellos: Array<number | undefined> = [];
    let firstWs: WebSocket | undefined;
    let resolveThirdHello!: () => void;
    const thirdHello = new Promise<void>((r) => (resolveThirdHello = r));

    const srv = await startServer((ws, connNum) => {
      ws.on('message', (raw) => {
        const frame = JSON.parse(String(raw));
        if (frame.type !== 'hello') return;
        hellos.push(frame.since);
        if (connNum === 1) {
          firstWs = ws;
          sendJson(ws, { type: 'hello_ok', session_id: 's', resumed: false, cursor: 0 });
        } else if (connNum === 2) {
          sendJson(ws, {
            type: 'hello_ok',
            session_id: 's',
            resumed: true,
            cursor: 5,
            resync_required: true,
          });
          setTimeout(() => ws.terminate(), 20);
        } else if (connNum === 3) {
          sendJson(ws, { type: 'hello_ok', session_id: 's', resumed: true, cursor: 5 });
          resolveThirdHello();
        }
      });
    });
    servers.push(srv);

    const client = new GatewayClient({ url: srv.url, agentId: 'a' });
    clients.push(client);
    await client.connect();
    sendJson(firstWs!, { type: 'token_stream', data: { content: 'x', cursor: 1 } });
    await new Promise((r) => setTimeout(r, 20));
    firstWs!.terminate();

    await thirdHello;
    expect(hellos).toEqual([undefined, 1, 1]);
  });

  it('delivers snapshots even when cursor does not increase, supports legacy state.cursor, and ignores invalid or foreign-session cursors', async () => {
    const hellos: Array<number | undefined> = [];
    const seenSnapshots: Array<Record<string, any>> = [];
    let conn1Ws: WebSocket | undefined;
    let resolveSecondHello!: () => void;
    const secondHello = new Promise<void>((r) => (resolveSecondHello = r));

    const srv = await startServer((ws, connNum) => {
      ws.on('message', (raw) => {
        const frame = JSON.parse(String(raw));
        if (frame.type !== 'hello') return;
        hellos.push(frame.since);
        if (connNum === 1) {
          conn1Ws = ws;
          sendJson(ws, { type: 'hello_ok', session_id: 's', resumed: false, cursor: 0 });
        } else if (connNum === 2) {
          sendJson(ws, { type: 'hello_ok', session_id: 's', resumed: true, cursor: 4 });
          resolveSecondHello();
        }
      });
    });
    servers.push(srv);

    const client = new GatewayClient({
      url: srv.url,
      agentId: 'a',
      onFrame: (f) => {
        if (f.type === 'snapshot') seenSnapshots.push(f);
      },
    });
    clients.push(client);
    await client.connect();

    // Advance cursor to 4 via live frame.
    sendJson(conn1Ws!, { type: 'token_stream', data: { content: 'a', cursor: 4 } });
    // Snapshot at same cursor 4 must still be delivered to onFrame.
    sendJson(conn1Ws!, { type: 'snapshot', state: { session_id: 's', event_cursor: 4, messages: [] } });
    // Foreign session snapshot must not change cursor, but still reaches onFrame.
    sendJson(conn1Ws!, { type: 'snapshot', state: { session_id: 'other', event_cursor: 99, messages: [] } });
    // Negative/non-integer snapshot cursor must not corrupt cursor.
    sendJson(conn1Ws!, { type: 'snapshot', state: { session_id: 's', event_cursor: -3, messages: [] } });
    // Legacy state.cursor field is adopted.
    sendJson(conn1Ws!, { type: 'snapshot', state: { session_id: 's', cursor: 7, messages: [] } });

    await new Promise((r) => setTimeout(r, 40));
    conn1Ws!.terminate();
    await secondHello;

    expect(seenSnapshots).toHaveLength(4);
    expect(hellos).toEqual([undefined, 7]);
  });
});

/**
 * Client of a gateway, in Node or in a browser.
 *
 * ```ts
 * import { GatewayClient } from 'praisonai/gateway/client';
 * const client = new GatewayClient({ url: 'ws://127.0.0.1:8765/ws', agentId: 'helper' });
 * await client.connect();
 * for await (const token of client.stream('Tell me a story')) process.stdout.write(token);
 * client.close();
 * ```
 *
 * Python parity: praisonai_bot/gateway/client.py. After a dropped connection it
 * connects again, continues the session and receives what it missed.
 */
import { backoff, openWebSocket, pause } from '../bots/socket';
import { callAndForget } from '../utils/callback';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import { randomUUID } from '../utils/uuid';

export interface GatewayClientOptions {
  /** Such as `ws://127.0.0.1:8765/ws`. */
  url: string;
  agentId: string;
  /** Token of the gateway. */
  token?: string;
  /** Continue this session. */
  sessionId?: string;
  /**
   * How to take part in the session `sessionId` of somebody else, if the gateway lets others in:
   * `'viewer'` only watches, `'member'` writes too. Questions of the others come to `onFrame` as
   * `{ type: 'message', data: { content, sender } }`.
   */
  role?: 'viewer' | 'member';
  /**
   * A tool asks for approval, and this client's token may answer. Return true to allow it, false to
   * refuse. Anything else, or an error, leaves the answer to other operators, until the time is up.
   */
  onApproval?: (request: GatewayApprovalRequest) => boolean | undefined | void | Promise<boolean | undefined | void>;
  /** Connect again after a dropped connection. Default: true. */
  reconnect?: boolean;
  /**
   * The client stopped for good: the gateway refused it, or another client continued its session
   * (`session_continued_elsewhere`). `connect()` tries again.
   */
  onReconnectPaused?: (code: string, nextStep?: string) => void;
  /** Every frame the gateway sends, also those that belong to no request. */
  onFrame?: (frame: Record<string, any>) => void;
}

export interface GatewayApprovalRequest {
  requestId: string;
  toolName: string;
  arguments: Record<string, unknown>;
  agentName: string;
  /** `low`, `medium`, `high` or `critical`. */
  riskLevel: string;
  sessionId?: string;
  /** Asked before the gateway was restarted: the answer is recorded, and starts nothing. */
  orphaned?: boolean;
  /** All of it in one sentence. */
  prompt: string;
}

/** The gateway refused the connection, and trying again would not help. */
export class GatewayConnectError extends Error {
  constructor(message: string, readonly code: string, readonly nextStep?: string) {
    super(message);
    this.name = 'GatewayConnectError';
  }
}

/** Close code for a client whose session another client continued. */
const TAKEN_OVER = 4000;
/** Close code for a message over the limit of the server. */
const TOO_BIG = 1009;
/** No greeting within this time: the attempt has failed. */
const GREETING_MS = 30_000;
/** A connection that lasted this long worked, so the next attempt need not wait long. */
const WORKED_MS = 10_000;
/** Messages that the gateway takes as a wish to stop, not as a question. */
const STOP_WORDS = /^(\/?stop|\/stop all|\/cancel)$/i;

interface Request {
  content: string;
  onToken?: (token: string) => void;
  resolve: (text: string) => void;
  reject: (error: Error) => void;
}

export class GatewayClient {
  /** Known after `connect()`. Pass it to a new client to continue the conversation. */
  sessionId: string | undefined;
  /** What this client is called in the frames of a session that several write in, such as `member-2`. */
  sender: string | undefined;
  private declare readonly options: GatewayClientOptions;
  private declare socket: any;
  /** Gets a member its place back after a dropped connection. */
  private declare memberKey: string | undefined;
  private declare stopped: AbortController | undefined;
  /** Requests without an answer yet; turns of a session run in this order. */
  private readonly requests = new Map<string, Request>();
  private cursor = 0;
  /** Largest message the gateway takes, in bytes. */
  private maxPayload = 0;
  private attempt = 0;
  /** Why there will be no connection until the next `connect()`. */
  private declare lost: Error | undefined;

  constructor(options: GatewayClientOptions) {
    setHidden(this, { options, socket: undefined, memberKey: undefined, stopped: undefined, lost: undefined });
    this.sessionId = options.sessionId;
  }

  get isConnected(): boolean {
    return this.socket !== undefined;
  }

  /** Connect and start, or continue, the session. */
  async connect(): Promise<void> {
    if (this.stopped) return;
    const mine = this.stopped = new AbortController();
    this.attempt = 0;
    try {
      await this.open(mine.signal);
    } catch (error) {
      if (this.stopped === mine) this.stopped = undefined;
      throw error;
    }
  }

  /** Disconnect. The gateway keeps the session for a while. */
  close(): void {
    this.stopped?.abort(); // Closes the socket too.
    this.stopped = this.socket = this.lost = undefined;
    this.failAll(new Error('The gateway client was closed.'));
  }

  /** Send a message and wait for the whole answer. */
  send(content: string, onToken?: (token: string) => void): Promise<string> {
    if (!this.stopped) return Promise.reject(this.lost ?? new Error('Call connect() first.'));
    return new Promise((resolve, reject) => {
      const id = randomUUID();
      this.requests.set(id, { content, onToken, resolve, reject });
      this.post(id, content);
    });
  }

  /** Send a message and read the answer as it is written. */
  async *stream(content: string): AsyncGenerator<string, string> {
    const tokens: string[] = [];
    let wake = () => {};
    let done = false;
    const answer = this.send(content, (token) => (tokens.push(token), wake()));
    const end = () => ((done = true), wake());
    answer.then(end, end);
    let read = 0;
    while (true) {
      while (tokens.length) {
        read++;
        yield tokens.shift()!;
      }
      if (done) break;
      await new Promise<void>((resolve) => (wake = resolve));
    }
    const text = await answer;
    if (!read && text) yield text; // An agent that does not stream.
    return text;
  }

  /** Cancel the current answer, or with `all` also the messages that wait. */
  abort(all = false): void {
    this.write({ type: 'abort', scope: all ? 'session' : 'turn' });
    // Messages that never start get no answer.
    if (all) for (const [id, request] of [...this.requests].slice(1)) {
      this.requests.delete(id);
      request.reject(new Error('Cancelled.'));
    }
  }

  /** Answer a tool that asks for approval, when `onApproval` did not. */
  approve(requestId: string, allow: boolean): void {
    this.write({ type: 'server_reply', request_id: requestId, value: allow === true ? 'allow' : 'deny' });
  }

  private async onApproval(request: Record<string, any>): Promise<void> {
    const { request_id: requestId, tool_name: toolName = '', agent_name: agentName = '', risk_level: riskLevel = 'medium', session_id: sessionId, orphaned, prompt } = request;
    try {
      const allow = await this.options.onApproval?.({ requestId, toolName, agentName, riskLevel, sessionId, prompt, arguments: request.arguments ?? {}, ...(orphaned ? { orphaned } : {}) });
      if (typeof allow === 'boolean') this.approve(requestId, allow);
    } catch (error) {
      void Logger.error('Gateway client: onApproval failed, so the request was not answered:', error);
    }
  }

  private write(frame: Record<string, unknown>, text = JSON.stringify(frame)): void {
    if (this.socket?.readyState === 1) this.socket.send(text);
  }

  /** Send the message of a request. While there is no connection it waits for the next one. */
  private post(id: string, content: string): void {
    const frame = { type: 'message', content, request_id: id };
    const text = JSON.stringify(frame);
    // The gateway would close the connection, and again after each reconnect.
    const size = this.socket && this.maxPayload && text.length * 3 > this.maxPayload ? new TextEncoder().encode(text).length : 0;
    if (size > this.maxPayload) {
      return this.settle(id, new Error(`The message is too long for the gateway: ${size} bytes, and it takes ${this.maxPayload}.`));
    }
    this.write(frame, text);
  }

  private settle(id: string, result: string | Error): void {
    const request = this.requests.get(id);
    this.requests.delete(id);
    if (result instanceof Error) request?.reject(result);
    else request?.resolve(result);
  }

  /** Connecting again would not help, so every request ends here, and later ones until `connect()`. */
  private end(error: Error): void {
    this.stopped = undefined;
    this.lost = error;
    this.failAll(error);
    if (error instanceof GatewayConnectError) this.tell('onReconnectPaused', () => this.options.onReconnectPaused?.(error.code, error.nextStep));
  }

  /** A callback that fails must not end the program, or keep an answer from its request. */
  private tell(name: string, callback: () => unknown): void {
    callAndForget(callback, (error) => void Logger.error(`Gateway client: ${name} failed:`, error));
  }

  private failAll(error: Error): void {
    for (const request of this.requests.values()) request.reject(error);
    this.requests.clear();
  }

  private async open(signal: AbortSignal): Promise<void> {
    const { url, token, agentId, role } = this.options;
    const target = new URL(url);
    // A browser cannot set headers on a WebSocket.
    if (token) target.searchParams.set('token', token);
    const socket = await openWebSocket('The gateway client', target.toString());
    await new Promise<void>((resolve, reject) => {
      let greeted = 0;
      // When the gateway was last heard of, and the timer that asks it.
      let heard = 0;
      let heartbeat: ReturnType<typeof setInterval> | undefined;
      const quit = (error: Error) => (clearInterval(heartbeat), reject(error), socket.close(1000));
      const closed = () => quit(new Error('The gateway client was closed.'));
      const silent = setTimeout(() => quit(new Error(`The gateway at ${target.host} did not answer.`)), GREETING_MS);
      signal.addEventListener('abort', closed);
      if (signal.aborted) closed();
      // No close event follows when the connection could not be opened, at least up to Node 22.20.
      socket.onerror = () => {
        if (socket.readyState !== 1) socket.onclose({});
      };
      socket.onopen = () => socket.send(JSON.stringify({
        type: 'hello', agent_id: agentId, protocol_min: 1, protocol_max: 1, capabilities: ['streaming'],
        ...(role ? { role } : {}),
        ...(this.memberKey ? { member_key: this.memberKey } : {}),
        ...(this.sessionId ? { session_id: this.sessionId, since: this.cursor } : {}),
      }));
      let ended = false;
      socket.onclose = (event: { code?: number }) => {
        // After an error both `onerror` and the close event come here.
        if (ended) return;
        ended = true;
        clearTimeout(silent);
        clearInterval(heartbeat);
        signal.removeEventListener('abort', closed);
        if (this.socket === socket) this.socket = undefined;
        if (!greeted) return reject(new Error(`The gateway at ${target.host} closed the connection (${event?.code ?? 1006}).`));
        if (signal.aborted) return;
        if (event?.code === TAKEN_OVER) {
          return this.end(new GatewayConnectError('Another client continued this session.', 'session_continued_elsewhere', 'do_not_retry'));
        }
        if (event?.code === TOO_BIG) {
          const [longest] = [...this.requests].sort(([, a], [, b]) => b.content.length - a.content.length);
          if (longest) this.settle(longest[0], new Error('The message is too long for the gateway, which closed the connection.'));
        }
        if (this.options.reconnect === false) return this.end(new Error('The connection to the gateway was lost.'));
        if (Date.now() - greeted > WORKED_MS) this.attempt = 0;
        void this.reconnect(signal);
      };
      /** The network can go without a word, and a dead socket may take minutes to say so. */
      const watch = (every: number) => {
        let due = Date.now() + every;
        heartbeat = setInterval(() => {
          const now = Date.now();
          // This computer slept: what came meanwhile is only read now, so the gateway gets one more interval.
          if (now - due > 2 * every) heard = now - every;
          due = now + every;
          if (now - heard < 2 * every) return this.write({ type: 'ping' });
          const { onclose } = socket;
          socket.onmessage = socket.onclose = null;
          socket.onerror = () => {};
          if (socket.terminate) socket.terminate();
          else socket.close();
          onclose({});
        }, every);
        heartbeat.unref?.();
      };
      socket.onmessage = (event: { data: unknown }) => {
        heard = Date.now();
        let frame: any;
        try {
          frame = JSON.parse(String(event.data));
        } catch {
          return;
        }
        if (signal.aborted || typeof frame?.type !== 'string') return;
        if (frame.type === 'hello_error') {
          reject(new GatewayConnectError(`The gateway refused the connection: ${frame.message}`, frame.code, frame.next_step));
          return socket.close(1000);
        }
        if (frame.type === 'hello_ok') {
          clearTimeout(silent);
          greeted = Date.now();
          this.maxPayload = Number(frame.policy?.max_payload) || 0;
          this.sessionId = frame.session_id;
          this.sender = frame.sender;
          this.memberKey = frame.member_key;
          if (!frame.resumed) this.cursor = frame.cursor ?? 0;
          if (frame.resync_required) this.failAll(new Error('The connection was lost for too long, and the answer with it.'));
          this.socket = socket;
          const every = Number(frame.policy?.heartbeat_ms);
          if (every > 0) watch(Math.min(every, 2 ** 31 - 1));
          // The gateway knows a request by its id, so one that arrived before is not run twice.
          for (const [id, { content }] of this.requests) this.post(id, content);
          return resolve();
        }
        if (this.socket === socket && frame.type !== 'pong') this.onFrame(frame);
      };
    });
  }

  private async reconnect(signal: AbortSignal): Promise<void> {
    while (!signal.aborted) {
      await pause(backoff(this.attempt++), signal);
      if (signal.aborted) return;
      try {
        return await this.open(signal);
      } catch (error) {
        if (!(error instanceof GatewayConnectError) || error.nextStep === 'wait_then_retry') continue;
        return this.end(error);
      }
    }
  }

  private onFrame(frame: Record<string, any>): void {
    if (frame.type === 'ping') this.write({ type: 'pong' });
    const event = frame.type === 'replay' ? { type: frame.event.type, ...(frame.event.type === 'response' ? frame.event.data : frame.event) } : frame;
    if (event.type === 'snapshot') {
      const state = event.state && typeof event.state === 'object' ? event.state : undefined;
      const snapshotCursor = state ? (state.event_cursor ?? state.cursor) : (event.cursor ?? event.data?.cursor);
      const matchesSession = !state?.session_id || !this.sessionId || state.session_id === this.sessionId;
      if (matchesSession && Number.isInteger(snapshotCursor) && snapshotCursor >= 0) {
        this.cursor = snapshotCursor;
      }
      this.tell('onFrame', () => this.options.onFrame?.(event));
      return;
    }
    const cursor = event.cursor ?? event.data?.cursor;
    if (Number.isInteger(cursor)) {
      if (cursor <= this.cursor) return;
      this.cursor = cursor;
    }
    this.tell('onFrame', () => this.options.onFrame?.(event));
    if (event.type === 'server_request' && event.request?.kind === 'approval') void this.onApproval(event.request);
    if (event.type === 'token_stream') {
      // Python does not say which request it is: the first that waits is the one the agent works on.
      // A sender says that several write here, so without an id it is somebody else's.
      const { content, request_id: id, sender } = event.data;
      const request: Request | undefined = id || sender ? this.requests.get(id) : this.requests.values().next().value;
      this.tell('onToken', () => request?.onToken?.(content));
    }
    if (event.type === 'error') this.settle(event.request_id, new Error(`The gateway refused the message: ${event.message}`));
    if (event.type === 'aborted' || event.type === 'no_active_turn') this.onStopped(event);
    if (event.type !== 'response' || event.status === 'accepted' || event.status === 'duplicate') return;
    const status = event.outcome?.status ?? event.status;
    this.settle(event.request_id, status === 'ok' ? event.content
      : new Error(status === 'aborted' ? 'Cancelled.' : event.content ?? event.reason ?? 'The gateway could not answer.'));
  }

  /** The answer to a message such as '/stop'. Python's gateway does not say which one it answers. */
  private onStopped(event: Record<string, any>): void {
    const ids = [...this.requests.keys()];
    const id = event.request_id ?? ids.find((each) => STOP_WORDS.test(this.requests.get(each)!.content.trim()));
    if (!this.requests.has(id)) return;
    // The first request was running and gets a frame of its own. Those that waited get none.
    if (event.pending_cancelled) ids.slice(1, ids.indexOf(id)).forEach((each) => this.settle(each, new Error('Cancelled.')));
    this.settle(id, event.type === 'aborted' ? 'Stopped.' : 'Nothing was running.');
  }
}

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
  /** `'viewer'` only watches the session `sessionId`, if the gateway lets others watch. */
  role?: 'viewer';
  /**
   * A tool asks for approval, and this client's token may answer. Return true to allow it, false to
   * refuse. Anything else, or an error, leaves the answer to other operators, until the time is up.
   */
  onApproval?: (request: GatewayApprovalRequest) => boolean | undefined | void | Promise<boolean | undefined | void>;
  /** Connect again after a dropped connection. Default: true. */
  reconnect?: boolean;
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

interface Request {
  content: string;
  onToken?: (token: string) => void;
  resolve: (text: string) => void;
  reject: (error: Error) => void;
}

export class GatewayClient {
  /** Known after `connect()`. Pass it to a new client to continue the conversation. */
  sessionId: string | undefined;
  private declare readonly options: GatewayClientOptions;
  private declare socket: any;
  private declare stopped: AbortController | undefined;
  /** Requests without an answer yet; turns of a session run in this order. */
  private readonly requests = new Map<string, Request>();
  private cursor = 0;

  constructor(options: GatewayClientOptions) {
    setHidden(this, { options, socket: undefined, stopped: undefined });
    this.sessionId = options.sessionId;
  }

  get isConnected(): boolean {
    return this.socket !== undefined;
  }

  /** Connect and start, or continue, the session. */
  async connect(): Promise<void> {
    if (this.stopped) return;
    this.stopped = new AbortController();
    try {
      await this.open(this.stopped.signal);
    } catch (error) {
      this.stopped = undefined;
      throw error;
    }
  }

  /** Disconnect. The gateway keeps the session for a while. */
  close(): void {
    this.stopped?.abort();
    this.stopped = undefined;
    this.socket?.close(1000);
    this.socket = undefined;
    this.failAll(new Error('The gateway client was closed.'));
  }

  /** Send a message and wait for the whole answer. */
  send(content: string, onToken?: (token: string) => void): Promise<string> {
    if (!this.stopped) return Promise.reject(new Error('Call connect() first.'));
    return new Promise((resolve, reject) => {
      const id = randomUUID();
      this.requests.set(id, { content, onToken, resolve, reject });
      this.write({ type: 'message', content, request_id: id });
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
    const { request_id: requestId, tool_name: toolName = '', agent_name: agentName = '', risk_level: riskLevel = 'medium', session_id: sessionId, prompt } = request;
    try {
      const allow = await this.options.onApproval?.({ requestId, toolName, agentName, riskLevel, sessionId, prompt, arguments: request.arguments ?? {} });
      if (typeof allow === 'boolean') this.approve(requestId, allow);
    } catch (error) {
      void Logger.error('Gateway client: onApproval failed, so the request was not answered:', error);
    }
  }

  private write(frame: Record<string, unknown>): void {
    if (this.socket?.readyState === 1) this.socket.send(JSON.stringify(frame));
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
      let greeted = false;
      socket.onerror = () => undefined; // A close event always follows.
      socket.onopen = () => socket.send(JSON.stringify({
        type: 'hello', agent_id: agentId, protocol_min: 1, protocol_max: 1, capabilities: ['streaming'],
        ...(role ? { role } : {}),
        ...(this.sessionId ? { session_id: this.sessionId, since: this.cursor } : {}),
      }));
      socket.onclose = (event: { code?: number }) => {
        if (this.socket === socket) this.socket = undefined;
        if (!greeted) return reject(new Error(`The gateway at ${target.host} closed the connection (${event?.code ?? 1006}).`));
        if (signal.aborted) return;
        if (this.options.reconnect === false) return this.failAll(new Error('The connection to the gateway was lost.'));
        void this.reconnect(signal);
      };
      socket.onmessage = (event: { data: unknown }) => {
        const frame = JSON.parse(String(event.data));
        if (frame.type === 'hello_error') {
          reject(new GatewayConnectError(`The gateway refused the connection: ${frame.message}`, frame.code, frame.next_step));
          return socket.close(1000);
        }
        if (frame.type === 'hello_ok') {
          greeted = true;
          this.sessionId = frame.session_id;
          if (!frame.resumed) this.cursor = frame.cursor ?? 0;
          if (frame.resync_required) this.failAll(new Error('The connection was lost for too long, and the answer with it.'));
          this.socket = socket;
          // The gateway knows a request by its id, so one that arrived before is not run twice.
          for (const [id, { content }] of this.requests) this.write({ type: 'message', content, request_id: id });
          return resolve();
        }
        if (this.socket === socket) this.onFrame(frame);
      };
    });
  }

  private async reconnect(signal: AbortSignal): Promise<void> {
    for (let attempt = 0; !signal.aborted; attempt++) {
      await pause(backoff(attempt), signal);
      if (signal.aborted) return;
      try {
        return await this.open(signal);
      } catch (error) {
        if (!(error instanceof GatewayConnectError) || error.nextStep === 'wait_then_retry') continue;
        this.stopped = undefined;
        return this.failAll(error);
      }
    }
  }

  private onFrame(frame: Record<string, any>): void {
    if (frame.type === 'ping') this.write({ type: 'pong' });
    const event = frame.type === 'replay' ? { type: frame.event.type, ...(frame.event.type === 'response' ? frame.event.data : frame.event) } : frame;
    const cursor = event.cursor ?? event.data?.cursor;
    if (Number.isInteger(cursor)) {
      if (cursor <= this.cursor) return;
      this.cursor = cursor;
    }
    this.options.onFrame?.(event);
    if (event.type === 'server_request' && event.request?.kind === 'approval') void this.onApproval(event.request);
    // The first request that waits is the one the agent works on.
    if (event.type === 'token_stream') this.requests.values().next().value?.onToken?.(event.data.content);
    if (event.type === 'error' && this.requests.has(event.request_id)) {
      this.requests.get(event.request_id)!.reject(new Error(`The gateway refused the message: ${event.message}`));
      this.requests.delete(event.request_id);
    }
    if (event.type !== 'response' || event.status === 'accepted' || event.status === 'duplicate') return;
    const request = this.requests.get(event.request_id);
    if (!request) return;
    this.requests.delete(event.request_id);
    const status = event.outcome?.status ?? event.status;
    if (status === 'ok') request.resolve(event.content);
    else request.reject(new Error(status === 'aborted' ? 'Cancelled.' : event.content ?? event.reason ?? 'The gateway could not answer.'));
  }
}

/**
 * One server for agents and chat bots.
 *
 * Clients talk to an agent over a WebSocket and see the answer as it is
 * written; bots of chat platforms (`praisonai/bots`) run in the same process.
 *
 * ```ts
 * import { WebSocketGateway } from 'praisonai/gateway/server';   // needs: npm install ws
 * const gateway = new WebSocketGateway({ agents: { helper: agent }, channels: [new Bot('telegram')] });
 * await gateway.start(); // ws://127.0.0.1:8765/ws
 * ```
 *
 * Python parity: praisonai_bot/gateway/server.py. The frames are the same, so
 * Python's `GatewayClient` works with this server. A `gateway.yaml` is read by
 * `gatewayFromConfig` in `praisonai/gateway/config`.
 */
import type { IncomingMessage, Server, ServerResponse } from 'http';
import type { Socket } from 'net';
import { isSdkAgent } from '../agent/fork';
import { goesOnLater, isSuspended } from '../agent/run-suspended';
import type { AgentEvent } from '../agent/simple';
import type { ApprovalStoreProtocol } from '../approval/store';
import type { Bot } from '../bots/bot';
import type { BotAgent } from '../bots/chat-bot';
import { answerNodeRequest, readRawBody } from '../bots/http';
import type { PairingStore } from '../bots/pairing';
import { AgentSessions, type ChatAgent } from '../os/agent-sessions';
import { redactError } from '../observability/redact';
import { isLoopbackHost, requireBindToken } from '../utils/bind-guard';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import { optionalImport } from '../utils/optional-import';
import { randomUUID } from '../utils/uuid';
import { requestUrl, toolErrorText } from '../utils/web-server';
import { GatewayAccess, scopeFor, type Operator, type OperatorGrant } from './access';
import { GatewayApprovals } from './approvals';
import type { GatewayConfig } from './config';
import { GatewayHooks, type GatewayHook } from './hooks';
import { GatewayEventType } from './index';
import type { Members, Seat } from './members';
import { GatewayMetrics } from './metrics';
import type { GatewayReloads, ReloadStatus } from './reload';
import type { SuspendedTurn } from './suspended-runs';
import { markServesOthers } from '../utils/serves-others';

export type { OperatorGrant, OperatorScope } from './access';

export const GATEWAY_PROTOCOL_VERSION = 1;

export interface WebSocketGatewayOptions {
  /** Default: 127.0.0.1. Any other address needs `authToken`. */
  host?: string;
  /** Default: 8765. 0 takes a free port. */
  port?: number;
  /** Clients send it as `Authorization: Bearer ...` or `?token=...`. Default: `GATEWAY_AUTH_TOKEN`. */
  authToken?: string;
  /**
   * What each token may do, such as `{ [opsToken]: ['read', 'approvals'] }`, or `{ scopes, agents }`
   * for a token that reaches some agents only. Then no other token is valid.
   */
  authScopes?: Record<string, OperatorGrant>;
  /**
   * What other clients may do in a session. `'private'` (default): nothing. `'read_only'`: watch.
   * `'shared'`: watch, or write too when they say `hello` with `role: 'member'` and their token has
   * `read` and `write`. A member may stop an answer; the session stays with who started it.
   * People are told apart by their tokens, so give each one of its own in `authScopes`: with one
   * `authToken` for all, everybody counts as who started the session.
   */
  sessionVisibility?: 'private' | 'read_only' | 'shared';
  /** Seconds a tool waits for an operator's approval before it is refused. Default: 120. */
  approvalTimeout?: number;
  /**
   * Keeps open approvals through a restart and records what operators decide, such as `new ApprovalStore()` of
   * `praisonai/approval/sqlite-store`. A turn of an agent with `onApproval: 'suspend'` goes on after an answer
   * that comes after a restart. Default: they are in memory only.
   *
   * Tool names, arguments and context are written as they are, so give the file the protection its contents need.
   * With `onApproval: 'suspend'` that is also what the client asked.
   * The first decision about a question stays in the record, also when a later refusal here still stopped the call.
   */
  approvalStore?: ApprovalStoreProtocol;
  /** Agents by the id clients ask for, or a list that is known by name. */
  agents?: Record<string, BotAgent> | BotAgent[];
  /** Bots to run here. One without an agent answers with the first agent. */
  channels?: Bot[];
  /** `POST /hooks/<path>` starts an agent. */
  hooks?: GatewayHook[];
  /** Web pages on other hosts that may connect, such as `https://app.example`. With a token also `'*'`, for all. */
  allowedOrigins?: string[];
  /** Clients connected at the same time. Default: 1000. */
  maxConnections?: number;
  /** Largest message of a client in bytes. Default: 1 MiB. */
  maxPayload?: number;
  /** Seconds between heartbeats. Default: 30. */
  heartbeatInterval?: number;
  /** Seconds a session is kept after its client left. Default: 3600. */
  sessionTimeout?: number;
  /** Where approved chat users are kept. Default: the file the Python gateway uses. */
  pairingStore?: PairingStore;
}

type Frame = Record<string, any>;
type Send = (status: number, body: unknown) => void;
interface Turn {
  content: string;
  requestId?: string;
  /** Who asks, in a session that several write in. */
  sender?: string;
  /** The token of the sender, or its name when all use one token. */
  person?: string;
  /** It goes on after an approval. */
  resumeRunId?: string;
}

interface Client {
  id: string;
  socket: any;
  operator: Operator;
  session?: Session;
  /** A session this client only watches. */
  watching?: Session;
  /** Its place in `session`, when it is a member and not the owner. */
  seat?: Seat<Client>;
  streaming: boolean;
  alive: boolean;
  /** Bytes it was sent at once to catch up, which do not count as reading slowly. */
  caughtUp?: number;
}

interface Session {
  id: string;
  agentId: string;
  client?: Client;
  /** The token that started it, when there are several. */
  owner?: string;
  viewers: Set<Client>;
  /** Who else writes here. Only with `sessionVisibility: 'shared'`. */
  members?: Members<Client>;
  /** The last frames, for a client that lost its connection. */
  events: Frame[];
  cursor: number;
  queue: Turn[];
  turn?: AbortController;
  /** The question that the turn answers. */
  asked?: Turn;
  requests: Map<string, string>;
  leftAt: number;
}

const KEPT_EVENTS = 1000;
const KEPT_REQUESTS = 1000;
/** Messages of one person that wait in a session several write in, so that nobody keeps the others out. */
const MAX_WAITING = 50;
/** A client that reads slower than this is dropped, or its backlog would fill the memory. */
const MAX_BUFFERED = 8 * 1024 * 1024;
const STOP_WORDS = ['/stop', 'stop', '/stop all', '/cancel'];
const T = GatewayEventType;

export class WebSocketGateway {
  readonly host: string;
  /** Asks the connected operators: `setApprovalBackend(gateway.approvals)`. */
  readonly approvals: GatewayApprovals;
  /** Served at `GET /metrics`. Add your own with `metrics.inc(name)`. */
  readonly metrics = new GatewayMetrics();
  private readonly hooks: GatewayHooks;
  private declare readonly options: WebSocketGatewayOptions;
  private readonly access: GatewayAccess;
  private readonly agents = new Map<string, BotAgent>();
  private readonly channels = new Map<string, Bot>();
  private readonly clients = new Set<Client>();
  private readonly sessions = new Map<string, Session>();
  private readonly conversations = new AgentSessions(1000, 'Gateway');
  private declare server: Server | undefined;
  private declare sockets: any;
  private declare beat: ReturnType<typeof setInterval> | undefined;
  private declare store: PairingStore | undefined;
  private declare Members: typeof Members | undefined;
  private startedAt = 0;
  /** How the last `reload()` went, also in `health()`. */
  readonly reloadStatus: ReloadStatus = { watcher: 'disabled', last_result: 'never', last_at: null, changed_paths: [], error: null };
  private declare starting: Promise<void> | undefined;
  /** Settles when the port is open, or cannot be opened. */
  private declare listening: Promise<void> | undefined;
  /** The configuration it was made from, set by `makeGateway()`. */
  private declare loaded: GatewayConfig | undefined;
  private declare reloads: Promise<GatewayReloads> | undefined;
  /** The bots whose messages are counted, with the name they are counted under. */
  private declare readonly counted: WeakMap<Bot, string>;

  constructor(options: WebSocketGatewayOptions = {}) {
    this.host = options.host ?? '127.0.0.1';
    this.access = new GatewayAccess(options.authToken || process.env.GATEWAY_AUTH_TOKEN, options.authScopes);
    if (options.authToken && !this.access.find(options.authToken)) {
      void Logger.warnAlways('Gateway: authToken is not valid, because authScopes does not list it.');
    }
    if (options.allowedOrigins?.includes('*') && !this.access.needsToken) {
      void Logger.warnAlways("Gateway: allowedOrigins '*' has no effect without a token, or every web page could use the agents.");
    }
    if (!['private', 'read_only', 'shared', undefined].includes(options.sessionVisibility)) {
      throw new Error("sessionVisibility must be 'private', 'read_only' or 'shared'.");
    }
    this.approvals = new GatewayApprovals(options.approvalTimeout ?? 120, options.approvalStore);
    setHidden(this, {
      options, server: undefined, sockets: undefined, beat: undefined,
      store: options.pairingStore, Members: undefined, starting: undefined, listening: undefined, loaded: undefined, reloads: undefined, counted: new WeakMap(),
    });
    const { agents = [] } = options;
    if (Array.isArray(agents)) agents.forEach((agent) => this.registerAgent(agent));
    else Object.entries(agents).forEach(([id, agent]) => this.registerAgent(agent, id));
    options.channels?.forEach((bot) => this.addChannel(bot));
    this.hooks = new GatewayHooks({
      findAgent: (id = this.listAgents()[0]) => (this.agents.has(id) ? { id } : undefined),
      runAgent: (agentId, session, message, signal) => this.runHook(agentId, session, message, signal),
      wake: (id) => {
        const session = this.sessions.get(id);
        if (session) session.leftAt = Date.now();
      },
      deliver: (channel, chatId, text) => this.sendToChannel(channel, chatId, text),
      count: (name, labels) => this.metrics.inc(name, 1, labels),
    });
    options.hooks?.forEach((hook) => this.registerHook(hook));
  }

  // ---- Agents and channels --------------------------------------------------

  /** Make an agent available. Returns the id clients ask for. */
  registerAgent(agent: BotAgent, id: string = agent.name ?? `agent-${this.agents.size + 1}`): string {
    if (typeof agent?.chat !== 'function') throw new Error('The gateway needs an agent with a chat() method.');
    this.agents.set(id, agent);
    return id;
  }

  unregisterAgent(id: string): boolean {
    return this.agents.delete(id);
  }

  listAgents(): string[] {
    return [...this.agents.keys()];
  }

  /**
   * Run a bot here. `agentId` picks its agent; without one the bot keeps its own, or gets the first agent.
   * `name` tells two bots of one platform apart, also at `/webhooks/<name>`.
   */
  addChannel(bot: Bot, agentId?: string, name: string = bot.platform): void {
    if (agentId !== undefined && !this.agents.has(agentId)) throw new Error(`The gateway has no agent '${agentId}'.`);
    if (agentId !== undefined) bot.setAgent(this.agents.get(agentId)!);
    this.channels.set(name, bot);
    const isNew = !this.counted.has(bot);
    this.counted.set(bot, name);
    if (isNew) bot.onMessage(() => this.metrics.inc('messages_inbound_total', 1, { channel: this.counted.get(bot)! }));
  }

  /** Stop a bot and take it out. False when there is none of this name. */
  async removeChannel(name: string): Promise<boolean> {
    const bot = this.channels.get(name);
    if (!bot) return false;
    this.channels.delete(name);
    await bot.stop();
    return true;
  }

  /** Serve `POST /hooks/<path>`. A hook of the same path is replaced. Returns the path. */
  registerHook(hook: GatewayHook): string {
    return this.hooks.register(hook);
  }

  unregisterHook(path: string): boolean {
    return this.hooks.unregister(path);
  }

  listHooks(): string[] {
    return this.hooks.list();
  }

  // ---- Running --------------------------------------------------------------

  get isRunning(): boolean {
    return this.server !== undefined;
  }

  /** The port in use, also when 0 was asked for. */
  get port(): number {
    return (this.server?.address() as { port: number } | null)?.port ?? this.options.port ?? 8765;
  }

  get url(): string {
    return `ws://${this.host.includes(':') ? `[${this.host}]` : this.host}:${this.port}/ws`;
  }

  /** Listen, and start the bots. A bot that cannot start is logged; the gateway runs without it. */
  start(): Promise<void> {
    if (this.starting) return this.starting;
    if (this.server) return Promise.resolve();
    this.listening = this.listen();
    const starting = this.starting = this.listening.then(() => this.startChannels()).finally(() => {
      if (this.starting === starting) this.starting = undefined;
    });
    return starting;
  }

  /**
   * Use the changed agents, bots and hooks of a configuration, while clients stay connected and
   * unchanged agents keep their conversations. What is not in use, and why, is in `error`.
   * Give a function to read the file, so that a file that cannot be read is in the status as well:
   * `gateway.reload(() => readGatewayConfig('gateway.yaml'))`.
   */
  async reload(next: GatewayConfig | (() => Promise<GatewayConfig>)): Promise<ReloadStatus> {
    this.reloads ??= import('./reload').then(({ GatewayReloads }) => new GatewayReloads({
      agents: this.agents, channels: this.channels, status: this.reloadStatus,
      addChannel: (bot, name) => this.addChannel(bot, undefined, name),
      registerHook: (hook) => this.registerHook(hook),
      unregisterHook: (path) => this.unregisterHook(path),
      isRunning: () => this.isRunning,
      started: () => this.starting,
    }, this.loaded));
    this.reloads.catch(() => (this.reloads = undefined)); // Such as a package that is being updated: the next one tries again.
    return (await this.reloads).reload(next);
  }

  private async listen(): Promise<void> {
    if (!this.access.needsToken) requireBindToken(this.host, undefined, { server: 'The gateway', hint: 'Pass authToken or set GATEWAY_AUTH_TOKEN' });
    // @ts-ignore - optional dependency
    const ws: any = await optionalImport('ws', () => import('ws'), { neededBy: 'The gateway' });
    if (this.options.sessionVisibility === 'shared') this.Members = (await import('./members')).Members;
    markServesOthers();
    const { createServer } = await import('http');
    const Sockets = ws.WebSocketServer ?? ws.default.WebSocketServer;
    const sockets = new Sockets({ noServer: true, maxPayload: this.options.maxPayload ?? 1024 * 1024 });
    const server = createServer((req, res) => void this.onRequest(req, res));
    server.on('upgrade', (req: IncomingMessage, socket: Socket, head: Buffer) => this.onUpgrade(sockets, req, socket, head));
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject);
      server.listen(this.options.port ?? 8765, this.host, () => {
        server.removeListener('error', reject);
        resolve();
      });
    });
    this.server = server;
    this.sockets = sockets;
    this.startedAt = Date.now();
    this.approvals.open((frame, may) => {
      for (const client of this.clients) if ((client.session || client.watching) && may(client.operator)) this.send(client, frame);
    }, {
      agents: () => [...this.agents.values()].filter(isSdkAgent),
      agent: (id) => { const agent = this.agents.get(id); return isSdkAgent(agent) ? agent : undefined; },
      goOn: (turn) => this.goOn(turn),
    });
    this.beat = setInterval(() => this.onBeat(), this.heartbeatMs);
  }

  private async startChannels(): Promise<void> {
    if (!this.server) return;
    await Promise.all([...this.channels].map(async ([name, bot]) => {
      try {
        if (!bot.hasAgent && this.agents.size) bot.setAgent(this.agents.values().next().value as BotAgent);
        await bot.start({ server: false });
      } catch (error) {
        void Logger.error(`Gateway: the ${name} bot did not start:`, error);
      }
    }));
  }

  /** Cancel running turns, stop the bots and close every connection. */
  async stop(): Promise<void> {
    // A port that is just being opened is closed again.
    if (!this.server) await this.listening?.catch(() => undefined);
    const { server } = this;
    if (!server) return;
    // Bots may still be connecting. The next start does not wait for them.
    this.server = this.starting = undefined;
    clearInterval(this.beat);
    const recorded = this.approvals.close();
    for (const client of this.clients) client.socket.close(1001, 'gateway stopped');
    for (const session of this.sessions.values()) this.abort(session, true, undefined, true);
    this.hooks.stop();
    await Promise.all([...this.channels.values()].map((bot) => bot.stop()));
    await (await this.reloads?.catch(() => undefined))?.stop();
    this.sockets.close();
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections?.();
      for (const client of this.clients) client.socket.terminate();
    });
    this.sessions.clear();
    await recorded;
  }

  health(): Record<string, unknown> {
    return {
      status: this.isRunning ? 'healthy' : 'stopped',
      uptime: this.isRunning ? (Date.now() - this.startedAt) / 1000 : 0,
      agents: this.agents.size,
      sessions: this.sessions.size,
      clients: this.clients.size,
      channels: Object.fromEntries([...this.channels].map(([name, bot]) => [name, { running: bot.isRunning }])),
      reload: { ...this.reloadStatus },
    };
  }

  private get heartbeatMs(): number {
    return (this.options.heartbeatInterval ?? 30) * 1000;
  }

  private onBeat(): void {
    for (const client of this.clients) {
      if (!client.alive) client.socket.terminate();
      client.alive = false;
      client.socket.ping();
    }
    const oldest = Date.now() - (this.options.sessionTimeout ?? 3600) * 1000;
    for (const [id, session] of this.sessions) {
      if (session.client || session.turn || session.leftAt >= oldest || session.members?.clients().length) continue;
      this.sessions.delete(id);
      for (const viewer of session.viewers) {
        this.leave(viewer);
        this.send(viewer, { type: 'left', session_id: id });
      }
    }
  }

  // ---- Who may connect --------------------------------------------------------

  /** Who sends this request. No operator for somebody who may not, and `wait` seconds after too many wrong tokens. */
  private identify(req: IncomingMessage, url: URL): { operator?: Operator; wait?: number } {
    if (!this.isOriginAllowed(req)) return {};
    if (!this.access.needsToken) return { operator: this.isLocal(req) ? this.access.local : undefined };
    return this.access.check(sourceOf(req), /^Bearer (.+)$/i.exec(req.headers.authorization ?? '')?.[1], url.searchParams.get('token'));
  }

  /** Without a token only this machine may connect, and not through a web page that points its name here. */
  private isLocal(req: IncomingMessage): boolean {
    try {
      return isLoopbackHost(new URL(`http://${req.headers.host}`).hostname);
    } catch {
      return false;
    }
  }

  /** A browser says which page opens the connection; other clients send no Origin. */
  private isOriginAllowed(req: IncomingMessage): boolean {
    const { origin } = req.headers;
    const { allowedOrigins = [] } = this.options;
    if (!origin || allowedOrigins.includes(origin) || (this.access.needsToken && allowedOrigins.includes('*'))) return true;
    try {
      return new URL(origin).host === req.headers.host;
    } catch {
      return false;
    }
  }

  // ---- HTTP ---------------------------------------------------------------------

  private async onRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const url = requestUrl(req.url);
    const send = (status: number, body: unknown) => {
      res.writeHead(status, { 'content-type': 'application/json' });
      res.end(JSON.stringify(body));
    };
    try {
      const { pathname } = url;
      if (pathname === '/health') return send(200, this.identify(req, url).operator?.may('read') ? this.health() : { status: this.health().status });
      if (pathname === '/live' || pathname === '/ready') return send(200, { status: 'ok' });

      const channel = this.channels.get(pathname.replace(/^\/webhooks\//, ''));
      if (pathname.startsWith('/webhooks/') && channel?.isRunning) {
        // The bot checks the signature of the platform itself.
        const { webhook } = await channel.adapter();
        return webhook ? await answerNodeRequest(webhook, req, res) : send(404, { error: 'not found' });
      }
      if (pathname.startsWith('/hooks/')) {
        return await this.hooks.handle(pathname.slice('/hooks/'.length), req, res, () => {
          // A token for some agents only, or only to read, does not start the agent of a hook.
          const { operator } = this.identify(req, url);
          return operator !== undefined && operator.may('write') && !operator.agents;
        });
      }
      const { operator, wait } = this.identify(req, url);
      if (wait) {
        res.setHeader('retry-after', wait);
        return send(429, { error: 'too many wrong tokens', retry_after_seconds: wait });
      }
      if (!operator) return send(401, { error: 'unauthorized' });
      if (pathname === '/metrics') {
        if (!operator.may('read')) return send(403, { error: 'insufficient scope', required_scope: 'read' });
        res.writeHead(200, { 'content-type': 'text/plain; version=0.0.4; charset=utf-8' });
        res.end(this.renderMetrics());
        return;
      }
      if (pathname === '/info') {
        return send(200, { name: 'praisonai-gateway', protocol: GATEWAY_PROTOCOL_VERSION, agents: this.listAgents().filter((id) => operator.reaches(id)), channels: [...this.channels.keys()], scopes: operator.scopes });
      }
      const needed = pathname.startsWith('/api/pairing/') ? 'pairing' : pathname.startsWith('/api/approval/') ? 'approvals' : undefined;
      if (needed && !operator.may(needed)) return send(403, { error: 'insufficient scope', required_scope: needed });
      if (needed === 'approvals') return await this.onApproval(pathname.slice('/api/approval/'.length), operator, req, send);
      if (needed) return await this.onPairing(pathname.slice('/api/pairing/'.length), req, send);
      send(404, { error: 'not found' });
    } catch (error) {
      void Logger.error('Gateway: a request failed:', redactError(error));
      if (!res.headersSent) send(500, { error: 'internal error' });
    }
  }

  private renderMetrics(): string {
    this.metrics.setGauge('active_sessions', this.sessions.size);
    this.metrics.setGauge('connected_clients', this.clients.size);
    this.metrics.clearGauge('channel_running');
    for (const [name, bot] of this.channels) this.metrics.setGauge('channel_running', bot.isRunning ? 1 : 0, { channel: name });
    return this.metrics.render();
  }

  private async onPairing(action: string, req: IncomingMessage, send: Send): Promise<void> {
    this.store ??= new (await import('../bots/pairing')).PairingStore();
    if (req.method === 'GET' && action === 'pending') {
      return send(200, { pending: this.store.listPending().map((p) => ({ channel_type: p.channelType, channel_id: p.channelId, created_at: p.createdAt })) });
    }
    if (req.method !== 'POST' || !['approve', 'revoke'].includes(action)) return send(404, { error: 'not found' });
    const body = await readJson(req, send);
    if (!body) return;
    const type = String(body.channel_type ?? '');
    const done = action === 'approve'
      ? (await this.store.approve(type, String(body.code ?? ''))) !== null
      : await this.store.revoke(String(body.channel_id ?? ''), type);
    send(done ? 200 : 404, done ? { ok: true } : { error: action === 'approve' ? 'invalid or expired code' : 'not paired' });
  }

  private async onApproval(action: string, operator: Operator, req: IncomingMessage, send: Send): Promise<void> {
    if (req.method === 'GET' && action === 'pending') {
      await this.approvals.refresh();
      return send(200, { pending: this.approvals.list(operator) });
    }
    if (req.method !== 'POST' || action !== 'resolve') return send(404, { error: 'not found' });
    const body = await readJson(req, send);
    if (!body) return;
    const approved = body.approved === true;
    // An approval for these arguments only cannot be remembered, so it counts once.
    const always = approved && body.allow_always === true && body.scope_to_args !== true;
    const found = await this.approvals.answer(operator, String(body.request_id ?? ''), { approved, always, reason: String(body.reason ?? '') });
    if (!found) return send(404, { error: 'Request not found, already resolved, or not yours to resolve' });
    send(200, { resolved: true, request_id: body.request_id, approved, allow_always: always, ...(found === true ? {} : found) });
  }

  // ---- WebSocket ------------------------------------------------------------------

  private onUpgrade(sockets: any, req: IncomingMessage, socket: Socket, head: Buffer): void {
    socket.on('error', () => undefined); // Node leaves a client that breaks off here to us.
    const url = requestUrl(req.url);
    if (url.pathname !== '/ws') {
      socket.end('HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n');
      return;
    }
    const { operator, wait } = this.identify(req, url);
    const refused = !this.isOriginAllowed(req) ? ['origin_not_allowed', 'This web page may not connect.', 4003, 'do_not_retry']
      : wait ? ['rate_limited', 'Too many wrong tokens.', 4008, 'wait_then_retry']
        : !operator ? ['auth_required', 'A valid token is needed.', 4003, 'reauthenticate']
          : this.clients.size >= (this.options.maxConnections ?? 1000) ? ['rate_limited', 'Too many connections.', 4008, 'wait_then_retry'] : null;
    sockets.handleUpgrade(req, socket, head, (connection: any) => {
      if (refused) {
        const [code, message, status, next] = refused as [string, string, number, string];
        connection.on('error', () => undefined);
        connection.send(JSON.stringify({ ...helloError(code, message, next), ...(wait ? { retry_after_seconds: wait } : {}) }));
        return connection.close(status, message);
      }
      this.onConnection(connection, operator!);
    });
  }

  private onConnection(socket: any, operator: Operator): void {
    const client: Client = { id: randomUUID(), socket, operator, streaming: false, alive: true };
    this.clients.add(client);
    socket.on('pong', () => (client.alive = true));
    socket.on('error', () => undefined); // A close event follows.
    socket.on('close', () => {
      this.clients.delete(client);
      this.leave(client);
    });
    socket.on('message', (data: Buffer) => {
      client.alive = true;
      let frame: Frame;
      try {
        frame = JSON.parse(data.toString());
        if (frame === null || typeof frame !== 'object') throw new Error();
      } catch {
        return this.send(client, { type: 'error', message: 'Invalid JSON' });
      }
      try {
        this.onFrame(client, frame);
      } catch (error) {
        void Logger.error('Gateway: a message could not be read:', error);
        this.send(client, { type: 'error', message: 'Invalid message' });
      }
    });
  }

  private send(client: Client | undefined, frame: Frame, text?: string): void {
    if (!client || client.socket.readyState !== 1) return;
    if (client.socket.bufferedAmount > MAX_BUFFERED + (client.caughtUp ?? 0)) return client.socket.terminate();
    client.socket.send(text ?? JSON.stringify(frame));
  }

  private onFrame(client: Client, frame: Frame): void {
    if (frame.type === 'ping') return this.send(client, { type: 'pong' });
    if (frame.type === 'pong') return;
    if (frame.type === 'hello' || frame.type === 'join') return this.hello(client, frame);
    const session = client.session ?? client.watching;
    if (frame.type !== 'leave') {
      const { request_id: id } = frame;
      const refuse = (error: Frame) => this.send(client, { type: 'error', ...error, ...(typeof id === 'string' ? { request_id: id } : {}) });
      const scope = scopeFor(frame.type);
      if (!client.operator.may(scope)) return refuse({ code: 'insufficient_scope', message: 'insufficient scope', required_scope: scope });
      if (session && frame.type === 'server_reply') return this.onReply(client, frame, refuse);
      if (client.watching) return refuse({ code: 'read_only', message: 'This client only watches the session' });
    }
    if (!session) return this.send(client, { type: 'error', message: 'Not joined to any session', ...(typeof frame.request_id === 'string' ? { request_id: frame.request_id } : {}) });
    switch (frame.type) {
      case 'message':
        return this.onMessage(client, session, frame);
      case 'abort':
      case T.MESSAGE_ABORT:
        return this.sendAborted(client, session, frame.scope === 'session');
      case 'leave':
        this.leave(client);
        return this.send(client, { type: 'left', session_id: session.id });
      default:
        return this.send(client, { type: 'error', message: `Unknown message type: ${String(frame.type).slice(0, 100)}` });
    }
  }

  /** Python parity: the answer to a `server_request`. */
  private onReply(client: Client, { request_id: id, value }: Frame, refuse: (error: Frame) => void): void {
    if (typeof id !== 'string' || !['allow', 'deny'].includes(value)) {
      return refuse({ code: 'invalid_value', message: "server_reply needs a request_id and the value 'allow' or 'deny'" });
    }
    // Every operator who was asked is told when a request is answered, this one too.
    if (this.approvals.answer(client.operator, id, { approved: value === 'allow' })) return;
    this.send(client, { type: 'server_reply_ack', request_id: id, status: 'unknown_request' });
  }

  /** Python parity: the 'hello' handshake, and the older 'join'. */
  private hello(client: Client, frame: Frame): void {
    const old = frame.type === 'join';
    const refuse = (code: string, message: string, next?: string) =>
      this.send(client, old ? { type: 'error', code, message } : helloError(code, message, next));
    const newest = frame.protocol_max ?? frame.protocol?.max ?? 1;
    const oldest = frame.protocol_min ?? frame.protocol?.min ?? 1;
    if (newest < 1) return refuse('protocol_unsupported', `Protocol version ${newest} is too old`, 'upgrade_client');
    if (oldest > GATEWAY_PROTOCOL_VERSION) return refuse('protocol_unsupported', `The server supports protocol ${GATEWAY_PROTOCOL_VERSION}`, 'downgrade_client');
    if (!client.operator.scopes.length) return refuse('auth_unauthorized', 'This token has no scopes', 'reauthenticate');
    const agentId = String(frame.agent_id ?? '');
    const { operator } = client;
    // An agent out of reach is not told apart from one that does not exist.
    if (!this.agents.has(agentId) || !operator.reaches(agentId)) return refuse('agent_not_found', `Agent not found: ${agentId.slice(0, 100)}`, 'do_not_retry');

    const asked = typeof frame.session_id === 'string' && frame.session_id.length <= 256 ? frame.session_id : '';
    let session = this.sessions.get(asked);
    const joins = frame.role === 'member';
    // Who may not join does not learn whether there is such a session.
    if (joins && !(session?.members && session.agentId === agentId && operator.may('read') && operator.may('write'))) {
      return refuse('auth_unauthorized', 'There is no session you may join under this id', 'do_not_retry');
    }
    if (session && session.agentId !== agentId) {
      return refuse('auth_unauthorized', 'Session does not belong to the requested agent', 'reauthenticate');
    }
    const foreign = session !== undefined && session.owner !== operator.principal;
    const watches = frame.role === 'viewer' || (foreign && !operator.may('write'));
    if (watches && !(session && ['read_only', 'shared'].includes(this.options.sessionVisibility!) && operator.may('read'))) {
      return refuse('auth_unauthorized', 'There is no session you may watch under this id', 'do_not_retry');
    }
    if (foreign && !watches && !joins) return refuse('auth_unauthorized', 'Session belongs to another operator', 'reauthenticate');
    const seat = joins ? session!.members!.seatFor(client, frame.member_key) : undefined;
    if (joins && !seat) return refuse('rate_limited', 'This session has too many members.', 'wait_then_retry');
    const resumed = session !== undefined;
    session ??= {
      // The id of a conversation is for those who can take part in it to choose.
      id: (operator.may('write') && asked) || randomUUID(), agentId, owner: operator.principal, viewers: new Set(),
      events: [], cursor: 0, queue: [], requests: new Map(), leftAt: 0,
      ...(this.Members ? { members: new this.Members<Client>() } : {}),
    };
    this.sessions.set(session.id, session);
    if (client.session !== session || watches || joins || client.seat) this.leave(client);
    if (watches) {
      session.viewers.add(client);
      client.watching = session;
    } else {
      const before = seat ? seat.client : session.client;
      if (before && before !== client) {
        // A client that comes back after a dropped connection takes its session over.
        before.session = before.seat = undefined;
        before.socket.close(4000, 'session continued elsewhere');
      }
      (seat ?? session).client = client;
      client.seat = seat;
      client.session = session;
    }
    const wants = frame.capabilities ?? frame.caps;
    client.streaming = Array.isArray(wants) && wants.includes('streaming');

    const since = Number.isInteger(frame.since) ? frame.since : null;
    // Whether frames the client missed are no longer kept.
    const gap = since !== null && since < session.cursor - session.events.length;
    // Its frames say who asked. With the key, a member that connects again is the same one.
    const own = session.members && !watches ? { sender: senderIn(session, client), ...(seat ? { role: 'member', member_key: seat.key } : {}) } : {};
    if (old) {
      this.send(client, { type: 'joined', session_id: session.id, agent_id: agentId, resumed, cursor: session.cursor, ...own });
    } else {
      this.send(client, {
        type: T.HELLO_OK,
        protocol: Math.min(newest, GATEWAY_PROTOCOL_VERSION),
        features: {
          methods: watches || !operator.may('write') ? ['leave'] : ['message', 'leave', 'abort'],
          events: [T.MESSAGE, T.ERROR, T.MESSAGE_ABORT,
            ...(client.streaming ? [T.TOKEN_STREAM, T.TOOL_CALL_STREAM, T.TOOL_RESULT_STREAM, T.RETRY_STREAM, T.STREAM_ERROR, T.STREAM_END] : [])],
        },
        policy: { max_payload: this.options.maxPayload ?? 1024 * 1024, max_buffered_bytes: MAX_BUFFERED, heartbeat_ms: this.heartbeatMs },
        session_id: session.id,
        resumed,
        cursor: session.cursor,
        ...(watches ? { role: 'viewer' } : own),
        ...(gap ? { resync_required: true } : {}),
      });
    }
    for (const request of this.approvals.openRequests(operator)) this.send(client, request);
    if (since === null) return;
    // Without this a client that missed much would be dropped, and again each time it comes back.
    client.caughtUp = Infinity;
    for (const event of session.events) {
      if (event.cursor <= since) continue;
      const { type, data = event, source = agentId } = event;
      this.send(client, { type: 'replay', event: { type, data: { ...data, cursor: event.cursor }, source, target: client.id } });
    }
    client.caughtUp = client.socket.bufferedAmount;
  }

  private leave(client: Client): void {
    const { session, seat } = client;
    client.session = client.seat = undefined;
    client.watching?.viewers.delete(client);
    client.watching = undefined;
    const place = seat ?? session;
    if (!session || place?.client !== client) return;
    // The turn goes on: its frames are kept for the client's return.
    place.client = undefined;
    session.leftAt = Date.now();
  }

  // ---- Turns ------------------------------------------------------------------------

  /** Send a frame of the session, and keep it for a client that has to connect again. */
  private deliver(session: Session, frame: Frame): void {
    const cursor = ++session.cursor;
    const sent = { ...frame, cursor, seq: cursor };
    session.events.push(sent);
    if (session.events.length > KEPT_EVENTS) session.events.shift();
    if (session.members) {
      const text = JSON.stringify(sent);
      for (const client of [session.client, ...session.members.clients(), ...session.viewers]) {
        if (client) this.send(client, sent, text);
      }
      return;
    }
    this.send(session.client, sent);
    for (const viewer of session.viewers) if (viewer.streaming || frame.type === 'response') this.send(viewer, sent);
  }

  private onMessage(client: Client, session: Session, frame: Frame): void {
    const { request_id: requestId } = frame;
    const content = typeof frame.content === 'string' ? frame.content : JSON.stringify(frame.content ?? '');
    const id = requestId === undefined || requestId === null ? {} : { request_id: requestId };
    if ('request_id' in id && (typeof requestId !== 'string' || requestId.length > 256)) {
      return this.send(client, { type: 'error', code: 'invalid_request_id', message: 'request_id must be a string of up to 256 characters' });
    }
    if (STOP_WORDS.includes(content.trim().toLowerCase())) {
      return this.sendAborted(client, session, ['/stop all', '/cancel'].includes(content.trim().toLowerCase()), id);
    }
    const sender = senderIn(session, client);
    const person = personIn(session, client);
    const key = requestKey(requestId, person);
    if ('request_id' in id) {
      // A client that is not sure whether its message arrived can send it again.
      const known = session.requests.get(key);
      if (known !== undefined) {
        this.metrics.inc('messages_duplicate_total', 1, { channel: 'websocket' });
        return this.send(client, {
          type: 'response', session_id: session.id, ...id,
          ...(known === content ? { status: 'duplicate' } : { status: 'error', reason: 'request-conflict' }),
        });
      }
    }
    if (person && session.queue.filter((turn) => turn.person === person).length >= MAX_WAITING) {
      return this.send(client, { type: 'error', code: 'queue_full', message: `${MAX_WAITING} of your messages wait for an answer already`, ...id });
    }
    if ('request_id' in id) {
      session.requests.set(key, content);
      // All that can wait, so that none of it runs twice.
      if (session.requests.size > (session.members ? 4 : 1) * KEPT_REQUESTS) session.requests.delete(session.requests.keys().next().value as string);
    }
    this.metrics.inc('messages_inbound_total', 1, { channel: 'websocket' });
    const busy = session.turn !== undefined;
    session.queue.push({ content, requestId, sender, person });
    this.send(client, {
      type: 'response', status: 'accepted', content: busy ? 'Message queued.' : 'Started processing.', session_id: session.id, ...id,
    });
    if (!busy) void this.runQueue(session);
  }

  private async runQueue(session: Session): Promise<void> {
    for (let next = session.queue.shift(); next; next = session.queue.shift()) {
      session.turn = new AbortController();
      session.asked = next;
      const startedAt = Date.now();
      if (!next.resumeRunId) {
        const question = { type: T.MESSAGE, data: { content: next.content, session_id: session.id, ...(next.sender ? answers(next) : {}) }, source: 'user', target: session.agentId };
        // In a shared session it is numbered as the answer is, so everybody gets it, also who asked and who comes back.
        if (session.members) this.deliver(session, question);
        else for (const viewer of session.viewers) this.send(viewer, question);
      }
      const outcome = await this.runTurn(session, next, session.turn.signal);
      if (outcome) {
        this.countTurn('websocket', startedAt, outcome.status);
        this.deliver(session, {
          type: 'response', status: 'final', content: outcome.content, session_id: session.id,
          outcome: { status: outcome.status }, ...answers(next),
        });
      }
      session.turn = undefined;
    }
  }

  /** Somebody has answered: the turn goes on in its session, which is made again when it is gone. */
  private goOn({ sessionId, agentId, owner, task, requestId, sender, person, runId }: SuspendedTurn): void {
    const known = this.sessions.get(sessionId);
    const isIts = known?.agentId === agentId && known.owner === owner;
    // Its client has seen frames with small numbers. It is told that some may be lost, and gets the answer.
    const session: Session = isIts ? known : {
      id: sessionId, agentId, owner, viewers: new Set(), events: [], cursor: Date.now(), queue: [],
      requests: new Map(requestId === undefined ? [] : [[requestKey(requestId, person), task]]), leftAt: Date.now(),
      ...(this.Members ? { members: new this.Members<Client>() } : {}),
    };
    if (!known) this.sessions.set(sessionId, session);
    session.queue.push({ content: task, requestId, sender, person, resumeRunId: runId });
    if (!session.turn) void this.runQueue(session);
  }

  /** Undefined: another gateway goes on with the turn, or did. */
  private async runTurn(session: Session, turn: Turn, signal: AbortSignal): Promise<{ status: string; content: string } | undefined> {
    const agent = this.agents.get(session.agentId);
    if (!agent) return { status: 'error', content: 'Agent not available' };
    const waits = { status: 'suspended', content: 'This waits for an approval. The answer comes when somebody has decided.' };
    if (!turn.resumeRunId && await this.approvals.isWaiting({ sessionId: session.id, agentId: session.agentId, owner: session.owner, requestId: turn.requestId, person: turn.person })) return waits;
    try {
      // With several operators, a conversation belongs to the token that started it, also after its session is gone.
      const conversation = session.owner ? `${session.owner}:${session.id}` : session.id;
      const text = await this.approvals.during({ sessionId: session.id, agentId: session.agentId, signal }, () =>
        this.conversations.run(agent as ChatAgent, conversation, (own) => this.ask(session, own, turn, signal)));
      if (!signal.aborted) return { status: 'ok', content: text };
    } catch (error) {
      if (!signal.aborted && isSuspended(error) && isSdkAgent(agent)) {
        await this.approvals.suspended(error, {
          runId: error.runId, task: turn.content, sessionId: session.id, agentId: session.agentId, owner: session.owner,
          requestId: turn.requestId, sender: turn.sender, person: turn.person,
        });
        return waits;
      }
      if (turn.resumeRunId && ['RUN_IN_USE', 'RUN_ENDED'].includes((error as { code?: string }).code!)) return undefined;
      if (!signal.aborted) {
        if (turn.resumeRunId) this.endRun(agent, turn.resumeRunId, 'failed');
        // The reason can hold internal detail, so it goes to the log only.
        void Logger.error(`Gateway: agent '${session.agentId}' failed:`, redactError(error));
        this.stream(session, T.STREAM_ERROR, { error: 'The agent failed.' });
        return { status: 'error', content: 'The agent could not answer. Please try again.' };
      }
    }
    if (turn.resumeRunId && signal.reason?.code !== 'RUN_GOES_ON_LATER') this.endRun(agent, turn.resumeRunId, 'cancelled');
    return { status: 'aborted', content: 'Stopped.' };
  }

  /** Its client was told that the turn is over, so no gateway goes on with it after a restart. */
  private endRun(agent: BotAgent | undefined, runId: string, outcome: 'cancelled' | 'failed'): void {
    if (!isSdkAgent(agent)) return;
    import('./cut-off-runs').then(({ endRun }) => endRun(agent, runId, outcome))
      .catch((error) => Logger.error(`Gateway: the end of the run '${runId}' could not be written:`, redactError(error)));
  }

  private async ask(session: Session, agent: any, { content, resumeRunId }: Turn, signal: AbortSignal): Promise<string> {
    if (!isSdkAgent(agent)) return replyText(await agent.chat(content));
    let answer = '';
    for await (const event of agent.streamEvents(content, { signal, ...(resumeRunId && { resumeRunId }) }) as AsyncIterable<AgentEvent>) {
      if (event.type === 'text') this.stream(session, T.TOKEN_STREAM, { content: event.delta });
      if (event.type === 'retry') this.stream(session, T.RETRY_STREAM, { metadata: { reason: event.reason, text: event.text } });
      if (event.type === 'tool_call') {
        this.stream(session, T.TOOL_CALL_STREAM, { tool_call: { id: event.callId, name: event.name, arguments: event.args } });
      }
      if (event.type === 'tool_result') {
        this.stream(session, T.TOOL_RESULT_STREAM, { tool_call: { id: event.callId, name: event.name, result: event.ok ? event.output : toolErrorText(event) }, metadata: { ok: event.ok } });
      }
      if (event.type === 'error') throw event.error;
      if (event.type === 'finish') answer = event.text;
    }
    this.stream(session, T.STREAM_END, {});
    return answer;
  }

  private countTurn(channel: string, startedAt: number, status: string): void {
    this.metrics.observe('gateway_turn_latency_seconds', (Date.now() - startedAt) / 1000, { channel, status });
  }

  private async runHook(agentId: string, session: string, message: string, signal: AbortSignal): Promise<string> {
    const startedAt = Date.now();
    let status = 'error';
    try {
      const reply = await this.approvals.during({ sessionId: session, agentId, signal }, () =>
        this.conversations.run(this.agents.get(agentId) as ChatAgent, session, async (own: any) => {
          signal.throwIfAborted();
          return isSdkAgent(own) ? own.chat(message, undefined, signal) : own.chat(message);
        }));
      signal.throwIfAborted();
      status = 'ok';
      return replyText(reply);
    } finally {
      this.countTurn('hook', startedAt, signal.aborted ? 'aborted' : status);
    }
  }

  /** Write to a chat of a bot that runs here. */
  private async sendToChannel(channel: string, chatId: string, text: string): Promise<boolean> {
    const bot = this.channels.get(channel);
    const result = bot?.isRunning ? await bot.sendMessage(chatId, text) : { ok: false, error: 'no such bot is running' };
    this.metrics.inc(result.ok ? 'outbound_sent_total' : 'outbound_failed_total', 1, { channel });
    if (!result.ok) void Logger.error(`Gateway: a message to ${channel}:${chatId} could not be sent: ${result.error}`);
    return result.ok;
  }

  private stream(session: Session, type: GatewayEventType, data: Frame): void {
    const frame = { type, data: { ...data, session_id: session.id, ...(session.asked ? answers(session.asked) : {}) }, source: session.agentId };
    if (!session.members && (!session.client || session.client.streaming)) return this.deliver(session, frame);
    // Not all asked for these, so they are not counted or kept: nobody misses a number, and a long
    // answer to one leaves the questions and answers that somebody else comes back for.
    for (const client of [session.client, ...session.members?.clients() ?? [], ...session.viewers]) if (client?.streaming) this.send(client, frame);
  }

  /** With `all` also the messages that wait: those of `person`, or everybody's. `isStopping`: the gateway ends, not the turns. */
  private abort(session: Session, all: boolean, person?: string, isStopping = false): { turn_aborted: boolean; pending_cancelled: number } {
    const stays = (turn: Turn) => !all || (person !== undefined && turn.person !== person);
    const cancelled = session.queue.filter((turn) => !stays(turn));
    session.queue = session.queue.filter(stays);
    // Nobody waits for ever, also not after a dropped connection.
    for (const turn of cancelled) {
      if (turn.resumeRunId && !isStopping) this.endRun(this.agents.get(session.agentId), turn.resumeRunId, 'cancelled');
      if (turn.requestId !== undefined) this.deliver(session, { type: 'response', status: 'final', content: 'Stopped.', session_id: session.id, outcome: { status: 'aborted' }, ...answers(turn) });
    }
    const running = session.turn !== undefined && !session.turn.signal.aborted;
    session.turn?.abort(isStopping && session.asked?.resumeRunId ? goesOnLater() : undefined);
    return { turn_aborted: running, pending_cancelled: cancelled.length };
  }

  private sendAborted(client: Client, session: Session, all: boolean, id: { request_id?: string } = {}): void {
    // What others still want to ask is for the owner to cancel, not for a member.
    const result = this.abort(session, all, client.seat && personIn(session, client));
    const type = result.turn_aborted || result.pending_cancelled ? 'aborted' : 'no_active_turn';
    this.send(client, { type, session_id: session.id, scope: all ? 'session' : 'turn', ...result, ...id });
  }
}

/** The name of a client in a session that several write in. */
function senderIn({ members }: Session, { seat }: Client): string | undefined {
  return members && (seat?.name ?? 'owner');
}

/** Whose messages are the same person's. Not by name: the next connection with the same token may have got it. */
function personIn(session: Session, client: Client): string | undefined {
  return session.members && (client.operator.principal ?? senderIn(session, client));
}

/** Two people may count their messages in the same way. */
function requestKey(requestId: string, person: string | undefined): string {
  return person ? `${person} ${requestId}` : requestId;
}

/** Who asked, and which request of theirs it was. */
function answers({ requestId, sender }: Turn): Frame {
  return { ...(requestId === undefined ? {} : { request_id: requestId }), ...(sender ? { sender } : {}) };
}

/** A team answers with one text per task; the last one is its result. */
function replyText(reply: unknown): string {
  const text = Array.isArray(reply) ? reply[reply.length - 1] : reply;
  return typeof text === 'string' ? text : JSON.stringify(text ?? '');
}

/** What a proxy adds to a request it passes on. */
const FORWARDED = ['x-forwarded-for', 'forwarded', 'x-real-ip', 'via', 'x-forwarded-host'];

/** Whom wrong tokens are counted for: the other end of the connection, but no program on this machine except a proxy. */
function sourceOf({ socket, headers }: IncomingMessage): string | undefined {
  const address = socket.remoteAddress ?? 'unknown';
  return isLoopbackHost(address) && !FORWARDED.some((name) => name in headers) ? undefined : address;
}

function helloError(code: string, message: string, next?: string): Frame {
  return { type: T.HELLO_ERROR, code, message, ...(next ? { next_step: next, next } : {}) };
}

/** The JSON object of a request, or undefined once it was refused. */
async function readJson(req: IncomingMessage, send: Send): Promise<Frame | undefined> {
  // A web page can post a form without asking, but not JSON.
  if (!/^application\/json/i.test(req.headers['content-type'] ?? '')) return void send(415, { error: 'send JSON' });
  try {
    return Object(JSON.parse((await readRawBody(req)) ?? ''));
  } catch {
    return void send(400, { error: 'invalid JSON' });
  }
}

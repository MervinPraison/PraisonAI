/**
 * What the protocol servers (A2A, AG-UI) share: where they listen, who may call
 * them, and how they are mounted in a server of your own.
 */
import type { Server } from 'http';
import type { Answerer } from '../agent/served-events';
import { FOREIGN_PAGE, isFromForeignPage, requireBindToken, tokenMatches } from '../utils/bind-guard';
import { setHidden } from '../utils/hidden';
import { corsHeaders, errorResponse, jsonResponse, sendResponse, toNodeHandler, type NodeHandler } from '../utils/web-server';
import { markServesOthers } from '../utils/serves-others';

export interface EndpointOptions {
  /** The agent that answers. Each conversation gets its own copy of it. */
  agent?: Answerer;
  /** A team that answers instead. Every run stands alone. */
  agents?: Answerer;
  /** Default: the agent's name */
  name?: string;
  /** Default: the agent's role */
  description?: string;
  /** Path in front of every route, such as `/api/v1` */
  prefix?: string;
  /**
   * Callers must send it as `Authorization: Bearer <token>`. `serve()` uses
   * `PRAISONAI_LAUNCH_AUTH_TOKEN` without it, and needs one of the two to
   * listen on anything but this machine.
   */
  authToken?: string;
  /** Sites whose pages may call this server; `['*']` for every site. Default: none. */
  corsOrigins?: string[];
  /** Conversations kept in memory (default: 1000); the least recently used goes first. */
  maxSessions?: number;
}

export abstract class AgentEndpoint {
  readonly agent?: Answerer;
  readonly agents?: Answerer;
  readonly name: string;
  readonly description: string;
  readonly prefix: string;
  authToken!: string | undefined;
  protected readonly corsOrigins?: string[];
  protected readonly maxSessions: number;
  private server!: Server | undefined;

  constructor(protected readonly kind: 'A2A' | 'AGUI', options: EndpointOptions) {
    const target: any = options.agent ?? options.agents;
    this.name = options.name || target?.name || 'PraisonAI Agent';
    this.description = options.description || target?.role || `PraisonAI Agent via ${kind === 'AGUI' ? 'AG-UI' : kind}`;
    const prefix = (options.prefix ?? '').replace(/^\/*|\/+$/g, '');
    this.prefix = prefix && `/${prefix}`;
    this.corsOrigins = options.corsOrigins;
    this.maxSessions = options.maxSessions ?? 1000;
    setHidden(this, { agent: options.agent, agents: options.agents, authToken: options.authToken, server: undefined });
    markServesOthers(); // also when mounted in a server of one's own
  }

  /** The answer to a request for one of this server's routes, or `undefined`. */
  protected abstract route(request: Request, path: string): Promise<Response | undefined>;

  /** Answers a web-standard request: `export const POST = server.handle` in Next.js, or Hono, Deno and Bun. */
  readonly handle = async (request: Request): Promise<Response> =>
    (await this.respond(request)) ?? jsonResponse({ error: 'Not found' }, 404);

  /** Middleware for Express and other Node servers: `app.use(server.getRouter())`. Other paths go on to `next()`. */
  getRouter(): NodeHandler {
    return toNodeHandler((request) => this.respond(request));
  }

  /** Start a server of its own. */
  async serve({ host = '127.0.0.1', port = 8000 }: { host?: string; port?: number } = {}): Promise<void> {
    if (this.server) throw new Error(`${this.kind}.serve(): already running. Call stop() first.`);
    this.requireAgent();
    this.authToken ||= process.env.PRAISONAI_LAUNCH_AUTH_TOKEN || undefined;
    requireBindToken(host, this.authToken, { server: `${this.kind}.serve()`, hint: `Pass new ${this.kind}({ authToken }) or set PRAISONAI_LAUNCH_AUTH_TOKEN` });
    const { createServer } = await import('http');
    const router = this.getRouter();
    const server = createServer((req, res) => {
      const { authToken, corsOrigins = [] } = this;
      const chosen = authToken || corsOrigins.includes('*') || corsOrigins.includes(req.headers.origin ?? '');
      void (!chosen && isFromForeignPage(req) ? sendResponse(jsonResponse({ error: FOREIGN_PAGE }, 403), res) : router(req, res));
    });
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject);
      server.listen(port, host, resolve);
    });
    this.server = server;
    const named = host === '0.0.0.0' || host === '::' ? 'localhost' : host.includes(':') ? `[${host}]` : host;
    const origin = `http://${named}:${(server.address() as { port: number }).port}`;
    this.started(origin);
    console.log(`${this.kind} server "${this.name}" running at ${origin}${this.prefix}`);
  }

  /** Stop the server that `serve()` started. */
  async stop(): Promise<void> {
    const { server } = this;
    this.server = undefined;
    if (!server) return;
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections();
    });
  }

  /** Called with the address once `serve()` listens. */
  protected started(_origin: string): void {}

  protected requireAgent(): Answerer {
    const target = this.agent ?? this.agents;
    if (!target) throw new Error(`${this.kind} needs an agent to answer: new ${this.kind}({ agent }) or { agents }.`);
    return target;
  }

  /** `undefined` when the caller may go on, else the 401. */
  protected unauthorized(request: Request): Response | undefined {
    if (!this.authToken) return undefined;
    const bearer = /^bearer\s+(.+)$/i.exec(request.headers.get('authorization') ?? '')?.[1];
    if (tokenMatches(bearer ?? request.headers.get('x-auth-token'), this.authToken)) return undefined;
    return jsonResponse({ error: 'Unauthorized' }, 401, { 'WWW-Authenticate': 'Bearer' });
  }

  private async respond(request: Request): Promise<Response | undefined> {
    const { pathname } = new URL(request.url);
    if (!pathname.startsWith(`${this.prefix}/`) && !pathname.startsWith('/.well-known/')) return undefined;
    const path = pathname.startsWith(`${this.prefix}/`) ? pathname.slice(this.prefix.length) : pathname;
    let response: Response | undefined;
    try {
      response = await this.route(request, path.replace(/\/$/, ''));
    } catch (error) {
      response = errorResponse(error);
    }
    if (!response || !this.corsOrigins) return response;
    const cors = corsHeaders({
      origin: this.corsOrigins,
      headers: ['Content-Type', 'Authorization', 'X-Auth-Token', 'A2A-Version', 'A2A-Extensions'],
    }, request.headers.get('origin'));
    for (const [name, value] of Object.entries(cors)) response.headers.set(name, value);
    return response;
  }
}

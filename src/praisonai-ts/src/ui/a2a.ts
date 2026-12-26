/**
 * Serves an agent or a team over A2A (Agent2Agent), so that agents built with
 * other frameworks can call it.
 *
 * Speaks A2A 1.0 and, for older clients, 0.3 (also PraisonAI's Python
 * `A2AClient`) over JSON-RPC. What the server keeps - tasks and conversations -
 * is in memory. Push notifications are not supported, and the card says so.
 *
 * Python parity: praisonaiagents/ui/a2a/a2a.py
 */
import type { Agent } from '../agent/simple';
import type { AgentTeam } from '../agent/team';
import { AgentEndpoint, type EndpointOptions } from './endpoint';
import { jsonResponse } from '../utils/web-server';
import type { A2AAgentCard, A2AAgentSkill } from '../protocols';

export interface A2AOptions extends EndpointOptions {
  /**
   * The address clients reach `/a2a` at, for the card. Default: the address
   * `serve()` listens on. Set it when the server is mounted in another one or
   * is behind a proxy.
   */
  url?: string;
  version?: string;
  /** What the agent can do, for the card. Default: its tools. */
  skills?: A2AAgentSkill[];
  /** Changes the card that callers with the token can ask for. */
  extendedAgentCardCallback?: (card: A2AAgentCard) => A2AAgentCard | Promise<A2AAgentCard>;
}

/**
 * @example
 * ```typescript
 * import { A2A, Agent } from 'praisonai';
 *
 * const a2a = new A2A({ agent: new Agent({ name: 'Helper', instructions: 'Help.' }) });
 * await a2a.serve({ port: 8000 });
 * // Card: GET /.well-known/agent-card.json    Calls: POST /a2a
 *
 * // Or in your own Express app:
 * app.use(a2a.getRouter());
 * ```
 */
export class A2A extends AgentEndpoint {
  readonly version: string;
  private readonly options: A2AOptions;
  private address?: string;
  private rpc?: Promise<import('./a2a-rpc').A2ARpc>;

  constructor(options: A2AOptions) {
    super('A2A', options);
    this.version = options.version ?? '1.0.0';
    this.options = { ...options, agent: undefined, agents: undefined, authToken: undefined };
  }

  get url(): string {
    return this.options.url ?? this.address ?? `http://localhost:8000${this.prefix}/a2a`;
  }

  /** What the server says about itself, for A2A 1.0 and 0.3 clients alike. */
  getAgentCard(): A2AAgentCard {
    const { url, version, authToken } = this;
    return {
      name: this.name,
      description: this.description,
      url,
      version,
      // A2A 1.0
      supportedInterfaces: [
        { url, protocolBinding: 'JSONRPC', protocolVersion: '1.0' },
        { url, protocolBinding: 'JSONRPC', protocolVersion: '0.3' },
      ],
      // A2A 0.3
      protocolVersion: '0.3.0',
      preferredTransport: 'JSONRPC',
      supportsAuthenticatedExtendedCard: Boolean(authToken),
      capabilities: { streaming: true, pushNotifications: false, extendedAgentCard: Boolean(authToken) },
      defaultInputModes: ['text/plain'],
      defaultOutputModes: ['text/plain'],
      skills: this.options.skills ?? this.skills(),
      ...(authToken && {
        // The fields of both versions: each reads its own.
        securitySchemes: { bearer: { type: 'http', scheme: 'bearer', httpAuthSecurityScheme: { scheme: 'bearer' } } },
        security: [{ bearer: [] }],
        securityRequirements: [{ schemes: { bearer: { list: [] } } }],
      }),
    };
  }

  /** The tools of the agent, or the agent itself when it has none. */
  private skills(): A2AAgentSkill[] {
    const members = (this.agents as AgentTeam | undefined)?.['agents'] ?? [this.agent as Agent | undefined];
    const tools: any[] = members.flatMap((agent) => agent?.['getFlatToolDefinitions']?.() ?? []);
    const byName = new Map(tools.map(({ name, description }) => [name, {
      id: name, name, description: description?.split('\n')[0] || `Tool: ${name}`, tags: ['tool'],
    }]));
    if (byName.size > 0) return [...byName.values()];
    return [{ id: 'chat', name: this.name, description: this.description, tags: ['agent'] }];
  }

  /** Stop the server that `serve()` started, and cancel the tasks that are still running. */
  async stop(): Promise<void> {
    await super.stop();
    (await this.rpc?.catch(() => undefined))?.cancelAll();
  }

  protected started(origin: string): void {
    this.address = `${origin}${this.prefix}/a2a`;
  }

  protected async route(request: Request, path: string): Promise<Response | undefined> {
    const reads = request.method === 'GET' || request.method === 'HEAD';
    // Anyone may see the card: it is how a client learns that it needs a token.
    if (reads && /^\/\.well-known\/agent(-card)?\.json$/.test(path)) return jsonResponse(this.getAgentCard());
    if (reads && path === '/status') return jsonResponse({ status: 'ok', name: this.name, version: this.version });
    if (path !== '/a2a') return undefined;
    if (request.method === 'OPTIONS') return new Response(null, { status: 204 });
    if (request.method !== 'POST') return jsonResponse({ error: 'Use POST' }, 405, { Allow: 'POST' });
    const refused = this.unauthorized(request);
    if (refused) return refused;
    this.rpc ??= import('./a2a-rpc').then(({ A2ARpc }) => new A2ARpc(this.requireAgent(), this.maxSessions));
    const { extendedAgentCardCallback: extend } = this.options;
    return (await this.rpc).handle(request, {
      private: Boolean(this.authToken),
      extendedCard: async () => (extend ? extend(this.getAgentCard()) : this.getAgentCard()),
    });
  }
}

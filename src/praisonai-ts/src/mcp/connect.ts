/**
 * The one place that opens a connection to an MCP server. `MCP`, `MCPClient`
 * and `createMCP()` all use it, so each of them reaches the same servers with
 * the same options. The official SDK does the protocol and is loaded here.
 */
import type { OAuthClientProvider as SDKOAuthClientProvider } from '@modelcontextprotocol/sdk/client/auth.js';
import type { SSEClientTransport } from '@modelcontextprotocol/sdk/client/sse.js';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import { HTTPStreamingTransport } from '../tools/mcpHttpStreaming';
import { buildChildEnv } from '../utils/child-env';
import { setHidden } from '../utils/hidden';
import { MissingPackageError, optionalImport } from '../utils/optional-import';
import type { MCPOAuthOptions } from './oauth';

/**
 * Supplies access tokens for an MCP server.
 *
 * For a sign-in in the browser use the `oauth` option, or an
 * `OAuthClientProvider` of `@modelcontextprotocol/sdk`.
 */
export interface OAuthClientProvider {
  /** Get the current access token */
  getAccessToken(): Promise<string | null>;
  /** Get a new access token, after the server refused the current one */
  refreshToken?(): Promise<string | null>;
  /** Not called: only the MCP SDK's own provider can start a sign-in */
  handleRedirect?(url: string): Promise<void>;
}

export interface MCPTarget {
  type: 'stdio' | 'http' | 'sse' | 'websocket';
  url?: string;
  headers?: Record<string, string>;
  authProvider?: OAuthClientProvider | SDKOAuthClientProvider;
  oauth?: boolean | MCPOAuthOptions;
  command?: string;
  args?: string[];
  env?: Record<string, string>;
  cwd?: string;
}

/** Time to connect, in ms. Programs such as npx may have to download the server first. */
export function defaultConnectTimeout(command?: string): number {
  const program = command?.split(/[\\/]/).pop()?.replace(/\.(cmd|exe|bat|ps1)$/i, '').toLowerCase();
  return ['npx', 'uvx', 'bunx', 'pnpm', 'yarn'].includes(program ?? '') ? 180_000 : 60_000;
}

/** What `connect()` may take: a person who signs in needs longer. */
export function connectTimeout(transport: Transport, timeout = 60_000): number {
  return timeout + ((transport as HTTPStreamingTransport).loginTimeout ?? 0);
}

/** True when the server does not know the session any more, so the request was not carried out. */
export const isLostSession = (error: unknown): boolean =>
  (error as { code?: unknown })?.code === 404 && (error as Error).constructor?.name === 'StreamableHTTPError';

/** The older SSE transport, with the sign-in and session handling of streamable HTTP. */
class SSETransport extends HTTPStreamingTransport {
  protected async create(options: ConstructorParameters<typeof SSEClientTransport>[1]) {
    const { SSEClientTransport } = await import('@modelcontextprotocol/sdk/client/sse.js');
    return new SSEClientTransport(this.address, options);
  }
}

/** The SDK's own cannot send headers, and says nothing useful when it fails. */
class WebSocketTransport implements Transport {
  onclose?: Transport['onclose'];
  onerror?: Transport['onerror'];
  onmessage?: Transport['onmessage'];
  private declare socket: any;
  private declare readonly headers: Record<string, string>;
  private closed = false;

  constructor(private readonly Socket: any, private readonly url: string, headers: Record<string, string>) {
    setHidden(this, { Socket, headers, socket: undefined });
  }

  async start(): Promise<void> {
    try {
      await this.open(['mcp']);
    } catch (error) {
      // The Python SDK's server insists on the subprotocol; some others do not know it.
      if (this.closed || !/subprotocol/.test((error as Error).message)) throw error;
      await this.open([]);
    }
  }

  private open(protocols: string[]): Promise<void> {
    return new Promise((resolve, reject) => {
      const socket = this.socket = new this.Socket(this.url, protocols, { headers: this.headers });
      let opened = false;
      socket.on('open', () => (opened = true, resolve()));
      socket.on('error', (error: Error) => opened ? this.onerror?.(error) : reject(error));
      socket.on('close', () => opened ? this.end() : reject(new Error('WebSocket connection closed')));
      socket.on('message', (data: unknown) => {
        let message;
        try {
          message = JSON.parse(String(data));
        } catch (error) {
          return this.onerror?.(error as Error);
        }
        this.onmessage?.(message);
      });
    });
  }

  private end(): void {
    if (this.closed) return;
    this.closed = true;
    this.onclose?.();
  }

  async send(message: unknown): Promise<void> {
    if (this.closed || !this.socket) throw new Error('WebSocket connection closed');
    await new Promise<void>((resolve, reject) => this.socket.send(JSON.stringify(message), (error?: Error) => error ? reject(error) : resolve()));
  }

  async close(): Promise<void> {
    const { socket } = this;
    socket?.close();
    // A server that does not answer must not keep the program running.
    setTimeout(() => socket?.terminate(), 1000).unref?.();
    this.end();
  }
}

/** The `ws` package, or undefined where only the WebSocket of the platform is there. */
async function loadWs(): Promise<any> {
  if (typeof process === 'undefined' || !process.versions?.node) return undefined;
  if (process.env.NEXT_RUNTIME === 'edge') {
    return undefined;
  } else {
    try {
      // @ts-ignore - optional dependency
      const ws: any = await optionalImport('ws', () => import('ws'), { neededBy: 'The MCP WebSocket transport' });
      return ws.default ?? ws.WebSocket;
    } catch (error) {
      if (error instanceof MissingPackageError && typeof (globalThis as any).WebSocket === 'function') return undefined;
      throw error;
    }
  }
}

/** Build a transport of the MCP SDK. */
export async function createTransport(target: MCPTarget): Promise<Transport> {
  switch (target.type) {
    case 'stdio': {
      if (!target.command) throw new Error('Command is required for stdio transport');
      // `else`, so that webpack leaves the import out of an edge route.
      if (process.env.NEXT_RUNTIME === 'edge') {
        throw new Error('An MCP server that is started as a command needs the Node.js runtime. Use `url` here.');
      } else {
        const { StdioClientTransport } = await import('@modelcontextprotocol/sdk/client/stdio.js');
        return new StdioClientTransport({
          // Not the keys of this program: an MCP server is somebody else's.
          command: target.command, args: target.args ?? [], env: buildChildEnv(target.env), cwd: target.cwd, stderr: 'inherit',
        });
      }
    }
    case 'http':
    case 'sse': {
      if (!target.url) throw new Error(`Server URL is required for ${target.type === 'sse' ? 'SSE' : 'HTTP'} transport`);
      const { authProvider, fetch } = authOptions(await providerOf(target));
      const Transport = target.type === 'sse' ? SSETransport : HTTPStreamingTransport;
      return new Transport(new URL(target.url), target.headers, authProvider, fetch);
    }
    case 'websocket': {
      if (!target.url) throw new Error('Server URL is required for WebSocket transport');
      if (target.oauth) throw new Error('The WebSocket transport cannot sign in. Use `http`, or send a token in `headers`.');
      const { authProvider: provider } = target;
      const token = provider && ('tokens' in provider ? (await provider.tokens())?.access_token : await provider.getAccessToken());
      const headers = { ...(token ? { Authorization: `Bearer ${token}` } : {}), ...target.headers };
      const Socket = await loadWs();
      if (Socket) return new WebSocketTransport(Socket, target.url, headers);
      if (Object.keys(headers).length > 0) {
        throw new Error('The WebSocket transport cannot send headers or tokens without Node.js and the `ws` package. Use `http` for a server that needs them.');
      }
      const { WebSocketClientTransport } = await import('@modelcontextprotocol/sdk/client/websocket.js');
      return new WebSocketClientTransport(new URL(target.url)) as Transport;
    }
    default:
      throw new Error(`Unknown transport type: ${(target as any).type}`);
  }
}

async function providerOf(target: MCPTarget): Promise<MCPTarget['authProvider']> {
  if (target.authProvider) return target.authProvider;
  const hasToken = Object.keys(target.headers ?? {}).some(name => name.toLowerCase() === 'authorization');
  if (target.oauth === false || hasToken) return undefined;
  if (process.env.NEXT_RUNTIME === 'edge') {
    if (target.oauth) throw new Error('The `oauth` option needs the Node.js runtime. Pass an `authProvider` here.');
  } else {
    try {
      const { providerFor } = await import('./oauth');
      return providerFor(target.url!, target.oauth);
    } catch (error) {
      // Without the option there may be a saved login, but there need not be a file system.
      if (target.oauth) throw error;
    }
  }
  return undefined;
}

/**
 * Finish a sign-in in a web app: call it with the `code` that the redirect
 * brought, then connect again. `auth` holds the same `oauth` settings, or is the
 * same `authProvider`, as in the call that failed with `InteractiveAuthRequired`.
 */
export async function finishMCPAuth(
  serverUrl: string, code: string, auth: MCPOAuthOptions | SDKOAuthClientProvider = {},
): Promise<void> {
  const sdk = await import('@modelcontextprotocol/sdk/client/auth.js');
  let provider: SDKOAuthClientProvider;
  if ('tokens' in auth) {
    provider = auth;
  } else if (process.env.NEXT_RUNTIME === 'edge') {
    throw new Error('The `oauth` settings need the Node.js runtime. Pass your `authProvider` here.');
  } else {
    // In an `else`, as in providerOf(): webpack ends the build of an edge route that can reach `http`.
    provider = new (await import('./oauth')).MCPOAuthProvider(serverUrl, auth);
  }
  await sdk.auth(provider, { serverUrl, authorizationCode: code });
}

/** Transport options for either kind of auth provider. The SDK can only use its own kind. */
function authOptions(
  provider?: OAuthClientProvider | SDKOAuthClientProvider,
): { authProvider?: SDKOAuthClientProvider; fetch?: typeof fetch } {
  if (!provider) return {};
  return 'tokens' in provider
    ? { authProvider: provider as SDKOAuthClientProvider, fetch: shareRefresh(provider as SDKOAuthClientProvider) }
    : { fetch: fetchWithToken(provider) };
}

/** Calls refused at the same time each refresh the token; a server may accept that only once. */
function shareRefresh(provider: SDKOAuthClientProvider): typeof fetch {
  let last: { token: string; replaces?: string; response: Promise<Response> } | undefined;
  return async (input, init) => {
    const { body } = init ?? {};
    const form = body instanceof URLSearchParams ? body : undefined;
    const token = form?.get('grant_type') === 'refresh_token' ? form.get('refresh_token') : null;
    if (!token) {
      const response = await fetch(input, init);
      const used = response.status === 401 && new Headers(init?.headers).get('Authorization');
      const current = used && (await provider.tokens())?.access_token;
      if (!used || !current || used === `Bearer ${current}`) return response;
      // Another call has refreshed the token since this one was sent.
      await response.body?.cancel();
      const headers = new Headers(init?.headers);
      headers.set('Authorization', `Bearer ${current}`);
      return fetch(input, { ...init, headers });
    }
    // An answer is shared until its tokens are saved. A server may let the refresh token stay
    // the same, and then a later refresh needs an answer of its own.
    const saved = await provider.tokens();
    const over = saved?.refresh_token === token && saved.access_token !== last?.replaces;
    if (last?.token !== token || over) {
      const mine = { token, replaces: saved?.access_token, response: fetch(input, init) };
      last = mine;
      const forget = () => { if (last === mine) last = undefined; };
      mine.response.then(response => { if (!response.ok) forget(); }, forget);
    }
    return (await last!.response).clone();
  };
}

/** `fetch` with the provider's token, refreshed once when the server answers 401. */
function fetchWithToken(provider: OAuthClientProvider): typeof fetch {
  let refreshing: Promise<string | null> | undefined;

  return async (input, init) => {
    const send = (token: string | null) => {
      const headers = new Headers(init?.headers);
      // As in the SDK, a header set by the caller wins.
      if (token && !headers.has('Authorization')) headers.set('Authorization', `Bearer ${token}`);
      return fetch(input, { ...init, headers });
    };

    const used = await provider.getAccessToken();
    const response = await send(used);
    if (response.status !== 401 || !provider.refreshToken) return response;

    // Requests refused at about the same time share one refresh.
    let token = await provider.getAccessToken();
    if (!token || token === used) {
      refreshing ??= provider.refreshToken().finally(() => { refreshing = undefined; });
      token = await refreshing;
    }
    if (!token) return response;
    await response.body?.cancel();
    return send(token);
  };
}

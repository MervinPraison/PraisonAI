/**
 * Browser sign-in (OAuth) for remote MCP servers.
 *
 * The official MCP SDK does the protocol: discovery, registration, PKCE and
 * refresh. This file adds what it leaves to the application: where a login is
 * kept, opening the browser and receiving the redirect. Logins are saved in
 * the same file, and the same format, as those of the Python SDK, so a server
 * is signed in to once.
 */
import { createHash, randomBytes } from 'crypto';
import * as http from 'http';
import * as path from 'path';
import type { OAuthClientProvider, OAuthDiscoveryState } from '@modelcontextprotocol/sdk/client/auth.js';
import type { OAuthClientInformationMixed, OAuthClientMetadata, OAuthTokens } from '@modelcontextprotocol/sdk/shared/auth.js';
import { readJson, updateJson } from '../cli/runtime/json-file';
import { requireBindToken } from '../utils/bind-guard';
import { getDataDir } from '../utils/data-dir';
import { setHidden } from '../utils/hidden';
import { timerDelay } from '../utils/timers';
import { requestUrl } from '../utils/web-server';
import { isUsable } from './share-refresh';

/** Where a browser comes back to after a sign-in, as in the Python SDK. */
export const OAUTH_REDIRECT_URL = 'http://127.0.0.1:19876/mcp/oauth/callback';

/** What is saved for one server. */
export interface MCPAuthEntry {
  server_url?: string;
  tokens?: Record<string, any>;
  client_info?: Record<string, any>;
  code_verifier?: string;
}

/** The saved logins: `mcp-auth.json` in the PraisonAI data folder, readable by its owner only. */
export class MCPAuthStorage {
  constructor(readonly filepath = path.join(getDataDir(), 'mcp-auth.json')) {}

  /** Every entry, by name. */
  all(): Record<string, MCPAuthEntry> {
    return readJson(this.filepath, Object.create(null));
  }

  /** The entry `name`, when it belongs to `serverUrl`. */
  getForUrl(name: string, serverUrl: string): MCPAuthEntry | undefined {
    const all = this.all();
    const entry = Object.prototype.hasOwnProperty.call(all, name) ? all[name] : undefined;
    return entry?.server_url === serverUrl ? entry : undefined;
  }

  /** The name under which a login for `serverUrl` is saved. */
  findByUrl(serverUrl: string): string | undefined {
    return Object.entries(this.all()).find(([, entry]) => entry?.server_url === serverUrl)?.[0];
  }

  /** Change fields of an entry; `undefined` removes one. Fields saved for another URL are dropped. */
  async update(name: string, serverUrl: string, fields: MCPAuthEntry): Promise<void> {
    await updateJson<Record<string, MCPAuthEntry>>(this.filepath, Object.create(null), (all) => {
      const own = Object.prototype.hasOwnProperty.call(all, name) ? all[name] : undefined;
      const value = { ...(own?.server_url === serverUrl ? own : {}), ...fields, server_url: serverUrl };
      Object.defineProperty(all, name, { value, enumerable: true, configurable: true, writable: true });
    });
  }

  /** Forget a login. */
  async remove(name: string): Promise<void> {
    await updateJson<Record<string, MCPAuthEntry>>(this.filepath, Object.create(null), (all) => { delete all[name]; });
  }
}

/** Settings of a browser sign-in. All are optional. */
export interface MCPOAuthOptions {
  /** Name under which the login is saved (default: the server's address). */
  name?: string;
  /** For servers where the app was registered by hand. Others register it themselves. */
  clientId?: string;
  clientSecret?: string;
  /** Permissions to ask for, separated by spaces (default: what the server suggests). */
  scope?: string;
  /** Where the browser comes back to. A loopback address is served here; for any other, use `finishMCPAuth()`. */
  redirectUri?: string;
  /** Address of a client metadata document, for servers that support one. */
  clientMetadataUrl?: string;
  /**
   * Whether this process may ask a person to sign in: `true`, `false`, or your own
   * function that shows the address. Default: only when run in a terminal.
   */
  openBrowser?: boolean | ((url: URL) => unknown);
  /** How long to wait for the person, in ms (default: 5 minutes). */
  callbackTimeout?: number;
  /** File for the login (default: `mcp-auth.json` in the PraisonAI data folder). */
  storageFile?: string;
}

/** A person has to sign in, and this process cannot ask one. */
export class InteractiveAuthRequired extends Error {
  readonly name = 'InteractiveAuthRequired';
  /** Send the person here, then call `finishMCPAuth()` with the `code` of the redirect. */
  readonly authorizationUrl!: string;

  constructor(serverUrl: string, authorizationUrl: string) {
    super(
      `${serverUrl} needs a sign-in in the browser. Run this program in a terminal, set ` +
      '`oauth: { openBrowser: true }`, or send the user to the `authorizationUrl` of this error.',
    );
    setHidden(this, { authorizationUrl });
  }
}

const inTerminal = () =>
  ['', '0', 'false'].includes((process.env.CI ?? '').toLowerCase()) && Boolean(process.stdin?.isTTY);

/** Signs in to one MCP server. Pass it as `authProvider`, or use the `oauth` option, which makes one. */
export class MCPOAuthProvider implements OAuthClientProvider {
  readonly redirectUrl: string;
  readonly clientMetadataUrl?: string;
  /** How long a sign-in may take, on top of the time a connection may take. */
  readonly loginTimeout: number;
  private readonly name!: string;
  private readonly options!: MCPOAuthOptions;
  private readonly storage!: MCPAuthStorage;
  private verifiers!: Map<string, string>;
  private verifier!: string | undefined;
  private login!: Promise<string> | undefined;
  private finishing!: Promise<void> | undefined;
  private tokenEndpoint?: string;

  constructor(readonly serverUrl: string, options: MCPOAuthOptions = {}) {
    const storage = new MCPAuthStorage(options.storageFile);
    setHidden(this, {
      options, storage, verifiers: new Map(), verifier: undefined, login: undefined, finishing: undefined,
      name: options.name ?? storage.findByUrl(serverUrl) ?? serverUrl,
    });
    this.redirectUrl = options.redirectUri ?? OAUTH_REDIRECT_URL;
    this.clientMetadataUrl = options.clientMetadataUrl;
    this.loginTimeout = timerDelay(options.callbackTimeout ?? 5 * 60_000);
  }

  get clientMetadata(): OAuthClientMetadata {
    return {
      client_name: 'PraisonAI',
      redirect_uris: [this.redirectUrl],
      grant_types: ['authorization_code', 'refresh_token'],
      response_types: ['code'],
      token_endpoint_auth_method: this.options.clientSecret ? 'client_secret_post' : 'none',
      scope: this.options.scope,
    };
  }

  private get entry(): MCPAuthEntry | undefined {
    return this.storage.getForUrl(this.name, this.serverUrl);
  }

  private save(fields: MCPAuthEntry): Promise<void> {
    return this.storage.update(this.name, this.serverUrl, fields);
  }

  state(): string {
    return randomBytes(32).toString('base64url');
  }

  clientInformation(): OAuthClientInformationMixed | undefined {
    const { clientId, clientSecret } = this.options;
    const saved = this.entry?.client_info as OAuthClientInformationMixed & { redirect_uris?: string[] } | undefined;
    if (clientId && saved?.client_id !== clientId) return { client_id: clientId, client_secret: clientSecret };
    // Registered for another redirect address: the server would refuse this one.
    if (!clientId && saved?.redirect_uris && !saved.redirect_uris.includes(this.redirectUrl)) return undefined;
    return saved?.client_id ? saved : undefined;
  }

  saveClientInformation(client: OAuthClientInformationMixed): Promise<void> {
    return this.save({ client_info: client });
  }

  tokens(): OAuthTokens | undefined {
    const tokens = this.entry?.tokens;
    return tokens?.access_token ? (tokens as OAuthTokens) : undefined;
  }

  saveTokens(tokens: OAuthTokens): Promise<void> {
    return this.save({
      tokens: {
        ...tokens,
        ...(tokens.expires_in ? { expires_at: Date.now() / 1000 + Number(tokens.expires_in) } : {}),
        // The Python SDK refreshes with these two fields.
        token_endpoint: this.tokenEndpoint ?? this.entry?.tokens?.token_endpoint,
      },
      code_verifier: undefined,
    });
  }

  saveDiscoveryState(state: OAuthDiscoveryState): void {
    this.tokenEndpoint = state.authorizationServerMetadata?.token_endpoint;
  }

  async saveCodeVerifier(verifier: string): Promise<void> {
    this.verifiers.set(challengeOf(verifier), verifier);
    // Another process may finish the sign-in.
    if (!this.login) await this.save({ code_verifier: verifier });
  }

  codeVerifier(): string {
    const verifier = this.verifier ?? this.entry?.code_verifier;
    if (!verifier) throw new Error(`No sign-in to ${this.serverUrl} was started.`);
    return verifier;
  }

  async redirectToAuthorization(url: URL): Promise<void> {
    // Calls refused at the same time share one sign-in, also the one that is just over.
    if (this.login || isUsable(this.tokens())) return;
    this.verifier = this.verifiers.get(url.searchParams.get('code_challenge') ?? '');
    this.verifiers.clear();
    const open = this.options.openBrowser ?? inTerminal();
    if (!open) throw new InteractiveAuthRequired(this.serverUrl, url.href);

    if (isLoopbackUrl(this.redirectUrl)) {
      const { code, ready, stop } = receiveRedirect(this.redirectUrl, url.searchParams.get('state') ?? '', this.loginTimeout);
      this.login = code;
      try {
        await ready;
        await this.show(url, open);
      } catch (error) {
        if (this.login === code) this.login = undefined;
        stop(error as Error);
        throw error;
      }
      return;
    }
    await this.show(url, open);
  }

  private async show(url: URL, open: true | ((url: URL) => unknown)): Promise<void> {
    if (typeof open === 'function') {
      await open(url);
      return;
    }
    console.error(`Sign in to ${this.serverUrl} in your browser. If it does not open, visit:\n  ${url.href}`);
    const { openBrowser } = await import('./open-browser');
    openBrowser(url);
  }

  /**
   * Wait until the person has signed in, then `finish` with the code. Several
   * callers share one sign-in. False when none is going on here, and none is just over.
   */
  async completeLogin(finish: (code: string) => Promise<void>): Promise<boolean> {
    if (!this.finishing) {
      if (!this.login) return isUsable(this.tokens());
      this.finishing = this.login.then(finish).finally(() => {
        this.finishing = this.login = this.verifier = undefined;
      });
    }
    await this.finishing;
    return true;
  }

  async invalidateCredentials(scope: 'all' | 'client' | 'tokens' | 'verifier' | 'discovery'): Promise<void> {
    if (scope === 'discovery') return;
    // The refusal was for older tokens, and others have signed in since.
    if (scope === 'tokens' && isUsable(this.tokens())) return;
    await this.save({
      ...(scope === 'all' || scope === 'client' ? { client_info: undefined } : {}),
      ...(scope === 'all' || scope === 'tokens' ? { tokens: undefined } : {}),
      ...(scope === 'all' || scope === 'verifier' ? { code_verifier: undefined } : {}),
    });
  }
}

/** The provider for `oauth`. Without the option a login that was saved before is used, as in Python. */
export function providerFor(serverUrl: string, oauth?: boolean | MCPOAuthOptions): MCPOAuthProvider | undefined {
  if (oauth) return new MCPOAuthProvider(serverUrl, oauth === true ? {} : oauth);
  if (oauth === false) return undefined;
  const name = new MCPAuthStorage().findByUrl(serverUrl);
  return name === undefined ? undefined : new MCPOAuthProvider(serverUrl, { name });
}

const challengeOf = (verifier: string) => createHash('sha256').update(verifier).digest('base64url');

function isLoopbackUrl(address: string): boolean {
  const url = new URL(address);
  return url.protocol === 'http:' && ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname);
}

// ------------------------------------------------------------- the redirect

interface Waiting { resolve: (code: string) => void; reject: (error: Error) => void }
interface Listener { ready: Promise<unknown>; waiting: Map<string, Waiting>; close: () => void }

/** One server per redirect address, shared by the sign-ins that are going on. */
const listeners = new Map<string, Listener>();

/** `ready` is when the address is served; `code` settles with the redirect that carries `state`. */
function receiveRedirect(address: string, state: string, timeout: number) {
  let listener = listeners.get(address);
  if (!listener) listeners.set(address, (listener = listen(address)));
  const { waiting, close } = listener;
  let settle!: Waiting;
  const code = new Promise<string>((resolve, reject) => { settle = { resolve, reject }; });
  waiting.set(state, settle);
  const timer = setTimeout(() => settle.reject(new Error('Nobody signed in in time.')), timeout);
  const done = code.finally(() => {
    clearTimeout(timer);
    waiting.delete(state);
    if (waiting.size > 0) return;
    if (listeners.get(address) === listener) listeners.delete(address);
    close();
  });
  done.catch(() => {}); // reported by completeLogin()
  const ready = listener.ready.catch((error: Error) => {
    throw new Error(`The address for the sign-in, ${address}, cannot be used: ${error.message}`);
  });
  return { code: done, ready, stop: settle.reject };
}

function listen(address: string): Listener {
  const target = new URL(address);
  const host = target.hostname.replace(/^\[|\]$/g, '');
  requireBindToken(host, undefined, { server: 'The MCP sign-in', hint: 'Use a loopback redirectUri' });
  const waiting = new Map<string, Waiting>();
  const server = http.createServer((req, res) => {
    const url = requestUrl(req.url);
    const answer = (status: number, text: string) => {
      res.writeHead(status, { 'Content-Type': 'text/plain; charset=utf-8', Connection: 'close' }).end(text);
    };
    if (url.pathname !== target.pathname) return answer(404, 'Not found');
    const login = waiting.get(url.searchParams.get('state') ?? '');
    if (!login) return answer(409, 'No sign-in is waiting for this request. Please start it again.');
    const error = url.searchParams.get('error');
    const code = url.searchParams.get('code');
    if (error || !code) {
      const reason = [error ?? 'no code', url.searchParams.get('error_description')].filter(Boolean).join(': ');
      login.reject(new Error(`The sign-in failed: ${reason}`));
      return answer(400, `The sign-in failed: ${reason}`);
    }
    login.resolve(code);
    answer(200, 'You are signed in. You can close this window.');
  });
  const ready = new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(Number(target.port || 80), host, resolve);
  });
  return { ready, waiting, close: () => { server.close(); } };
}

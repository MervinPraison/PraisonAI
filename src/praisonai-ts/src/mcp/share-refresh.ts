/**
 * Refreshing the token of an MCP server. The official SDK refreshes for each request that was
 * refused, reads the token when it starts and saves the new one when it is done. Requests that
 * run together would each use up a refresh token that may work only once.
 *
 * What decides here is what the server said, not when a token was saved: a token is good until
 * the server has refused it.
 */
import type { OAuthClientProvider } from '@modelcontextprotocol/sdk/client/auth.js';
import type { OAuthTokens } from '@modelcontextprotocol/sdk/shared/auth.js';

/** How many tokens are remembered. */
const KEPT = 100;

/** Access tokens that a server has refused in this process. */
const refused = new Set<string>();
/** The answers to refreshes, by address and refresh token. Every connection of this process shares them. */
const refreshes = new Map<string, Promise<Answer>>();

interface Answer { status: number; headers: Headers; body: string; tokens?: Partial<OAuthTokens> }

function keepNewest(all: Set<string> | Map<string, unknown>): void {
  if (all.size > KEPT) all.delete(all.keys().next().value!);
}

/** Whether these tokens can still be used, as far as is known. */
export const isUsable = (tokens: Partial<OAuthTokens> | undefined): boolean =>
  Boolean(tokens?.access_token) && !refused.has(tokens!.access_token!);

async function ask(input: Parameters<typeof fetch>[0], init: RequestInit | undefined): Promise<Answer> {
  const response = await fetch(input, init);
  const body = await response.text();
  let tokens: Answer['tokens'];
  if (response.ok) {
    try { tokens = JSON.parse(body); } catch { /* the SDK reports it */ }
  }
  return { status: response.status, headers: new Headers({ 'Content-Type': response.headers.get('Content-Type') ?? 'application/json' }), body, tokens };
}

/** The answer to a refresh with `token`: an earlier one, as long as the server takes what it gave. */
async function refresh(token: string, input: Parameters<typeof fetch>[0], init: RequestInit | undefined): Promise<Answer> {
  const address = input instanceof Request ? input.url : String(input);
  for (;;) {
    const key = `${address} ${token}`;
    const known = refreshes.get(key);
    if (known) {
      const answer = await known.catch(() => undefined);
      if (answer && isUsable(answer.tokens)) return answer;
      // That token was used up, and what came of it has ended too: go on with the next one.
      const next = answer?.tokens?.refresh_token;
      if (next && next !== token) {
        token = next;
        const body = new URLSearchParams(init!.body as URLSearchParams);
        body.set('refresh_token', next);
        init = { ...init, body };
        continue;
      }
      // Another caller may have asked again while this one waited.
      if (refreshes.get(key) !== known && refreshes.has(key)) continue;
    }
    const mine = ask(input, init);
    refreshes.set(key, mine);
    keepNewest(refreshes);
    const forget = () => { if (refreshes.get(key) === mine) refreshes.delete(key); };
    mine.then((answer) => { if (!answer.tokens) forget(); }, forget);
    return mine;
  }
}

/** Saved tokens as the server gave them, for a caller that wanted to refresh older ones. */
function asAnswer({ expires_at, ...tokens }: Partial<OAuthTokens> & { expires_at?: number }): Response {
  const left = typeof expires_at === 'number' ? Math.max(1, Math.round(expires_at - Date.now() / 1000)) : tokens.expires_in;
  return new Response(JSON.stringify({ ...tokens, expires_in: left }), { headers: { 'Content-Type': 'application/json' } });
}

/** Whether the server wants another token than the one sent: it has ended, or allows too little. */
const wantsAnother = (response: Response) => response.status === 401
  || (response.status === 403 && /insufficient_scope/.test(response.headers.get('WWW-Authenticate') ?? ''));

/** `fetch` for a provider of the official SDK, for its requests to the server and to the sign-in. */
export function shareRefresh(provider: OAuthClientProvider): typeof fetch {
  return async (input, init) => {
    const form = init?.body instanceof URLSearchParams ? init.body : undefined;
    const token = form?.get('grant_type') === 'refresh_token' ? form.get('refresh_token') : null;
    if (token) {
      // Refreshed since the request was refused, here or in another process.
      const saved = await provider.tokens();
      if (saved && isUsable(saved)) return asAnswer(saved);
      const { status, headers, body } = await refresh(token, input, init);
      return new Response(body, { status, headers });
    }

    let response = await fetch(input, init);
    let used = new Headers(init?.headers).get('Authorization')?.replace(/^Bearer /i, '');
    // A token of the caller's own headers is not the provider's. Each round has a newer token.
    while (used && wantsAnother(response)) {
      refused.add(used);
      keepNewest(refused);
      if (response.status !== 401) break;
      const current = await provider.tokens();
      if (!current || current.access_token === used || !isUsable(current)) break;
      await response.body?.cancel();
      const headers = new Headers(init?.headers);
      headers.set('Authorization', `Bearer ${(used = current.access_token)}`);
      response = await fetch(input, { ...init, headers });
    }
    return response;
  };
}

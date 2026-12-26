/** An MCP server behind OAuth, made with the official SDK's own authorization router. */
import { randomUUID } from 'node:crypto';
import type { AddressInfo } from 'node:net';
import { createServer } from 'node:http';
import { InvalidGrantError, InvalidTokenError } from '@modelcontextprotocol/sdk/server/auth/errors.js';
import { requireBearerAuth } from '@modelcontextprotocol/sdk/server/auth/middleware/bearerAuth.js';
import { getOAuthProtectedResourceMetadataUrl, mcpAuthRouter } from '@modelcontextprotocol/sdk/server/auth/router.js';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';

// Comes with the MCP SDK; it has no types here.
const express = require('express');

export async function startOAuthServer({ sameRefreshToken = false } = {}) {
  const app = express();
  const http = createServer(app);
  await new Promise<void>(resolve => http.listen(0, '127.0.0.1', resolve));
  const base = `http://127.0.0.1:${(http.address() as AddressInfo).port}`;

  const clients = new Map<string, any>();
  const codes = new Map<string, { challenge: string; client: string }>();
  const access = new Set<string>();
  const refresh = new Set<string>();
  const seen = { registrations: 0, logins: 0, refreshes: 0 };
  const issue = (client: string) => {
    const tokens = { access_token: randomUUID(), refresh_token: randomUUID(), token_type: 'bearer', expires_in: 3600 };
    access.add(tokens.access_token);
    refresh.add(`${client} ${tokens.refresh_token}`);
    return tokens;
  };
  const provider: any = {
    clientsStore: {
      getClient: (id: string) => clients.get(id),
      registerClient: (client: any) => { seen.registrations++; clients.set(client.client_id, client); return client; },
    },
    // Stands for the page on which a person agrees.
    async authorize(client: any, params: any, res: any) {
      seen.logins++;
      const code = randomUUID();
      codes.set(code, { challenge: params.codeChallenge, client: client.client_id });
      const back = new URL(params.redirectUri);
      back.searchParams.set('code', code);
      if (params.state) back.searchParams.set('state', params.state);
      res.redirect(back.href);
    },
    challengeForAuthorizationCode: async (_client: any, code: string) => codes.get(code)!.challenge,
    async exchangeAuthorizationCode(client: any, code: string) {
      if (!codes.delete(code)) throw new InvalidGrantError('unknown code');
      return issue(client.client_id);
    },
    // Each refresh token works once, unless they stay the same, and ends the access tokens before it.
    async exchangeRefreshToken(client: any, token: string) {
      seen.refreshes++;
      if (sameRefreshToken) {
        access.clear();
        return { ...issue(client.client_id), refresh_token: undefined };
      }
      if (!refresh.delete(`${client.client_id} ${token}`)) throw new InvalidGrantError('refresh token used before');
      access.clear();
      return issue(client.client_id);
    },
    async verifyAccessToken(token: string) {
      if (!access.has(token)) throw new InvalidTokenError('expired');
      return { token, clientId: 'c', scopes: [], expiresAt: Date.now() / 1000 + 60 };
    },
  };

  const mcp = () => {
    const server = new McpServer({ name: 'private', version: '1.0.0' });
    server.registerTool('ping', {}, async () => ({ content: [{ type: 'text', text: 'pong' }] }));
    return server;
  };
  app.use(mcpAuthRouter({ provider, issuerUrl: new URL(base), resourceServerUrl: new URL(`${base}/mcp`) }));
  const auth = requireBearerAuth({ verifier: provider, resourceMetadataUrl: getOAuthProtectedResourceMetadataUrl(new URL(`${base}/mcp`)) });
  app.post('/mcp', auth, async (req: any, res: any) => {
    const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined });
    await mcp().connect(transport);
    await transport.handleRequest(req, res);
  });
  app.get('/mcp', auth, (_req: any, res: any) => { res.status(405).end(); });
  const sse = new Map<string, SSEServerTransport>();
  app.get('/mcp/sse', auth, async (_req: any, res: any) => {
    const transport = new SSEServerTransport('/messages', res);
    sse.set(transport.sessionId, transport);
    await mcp().connect(transport);
  });
  app.post('/messages', auth, async (req: any, res: any) => { await sse.get(String(req.query.sessionId))!.handlePostMessage(req, res); });

  return {
    base,
    seen,
    /** Access tokens stop working; refresh tokens too, when `all`. */
    expire(all = false) { access.clear(); if (all) refresh.clear(); },
    close: () => new Promise<void>(resolve => { http.close(() => resolve()); http.closeAllConnections(); }),
  };
}

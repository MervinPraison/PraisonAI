/** createMCP with an auth provider, against a real MCP server that checks the token. */
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { SSEServerTransport } from '@modelcontextprotocol/sdk/server/sse.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { createMCP, type MCPClient, type OAuthClientProvider } from '../../../src/ai/mcp';

let http: Server;
let base: string;
let accepted: string;
let refused: number;
let client: MCPClient | undefined;

beforeEach(async () => {
  accepted = 'good';
  refused = 0;
  const sse = new Map<string, SSEServerTransport>();
  const mcp = () => {
    const server = new McpServer({ name: 'test', version: '1.0.0' });
    server.registerTool('ping', {}, async () => ({ content: [{ type: 'text', text: 'pong' }] }));
    return server;
  };
  http = createServer(async (req, res) => {
    if (req.headers.authorization !== `Bearer ${accepted}`) {
      if (req.method === 'POST') refused++;
      res.writeHead(401).end();
      return;
    }
    const url = new URL(req.url!, 'http://localhost');
    if (url.pathname === '/sse') {
      const transport = new SSEServerTransport('/messages', res);
      sse.set(transport.sessionId, transport);
      await mcp().connect(transport);
    } else if (url.pathname === '/messages') {
      await sse.get(url.searchParams.get('sessionId')!)!.handlePostMessage(req, res);
    } else if (req.method !== 'POST') {
      res.writeHead(405).end();
    } else {
      const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined });
      await mcp().connect(transport);
      await transport.handleRequest(req, res);
    }
  });
  await new Promise<void>((resolve) => http.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${(http.address() as AddressInfo).port}`;
});
afterEach(async () => {
  await client?.close();
  client = undefined;
  http.closeAllConnections();
  await new Promise((resolve) => http.close(resolve));
});

describe.each([['http', '/mcp'], ['sse', '/sse']] as const)('createMCP over %s', (type, path) => {
  const connect = async (authProvider: any) =>
    (client = await createMCP({ transport: { type, url: base + path, authProvider } }));
  const ping = async () => (await (await client!.tools()).ping.execute({})).content[0].text;

  it('sends the token of our own provider type', async () => {
    const provider: OAuthClientProvider = { getAccessToken: async () => 'good' };
    await connect(provider);
    expect(await ping()).toBe('pong');
    expect(refused).toBe(0);
  });

  it('refreshes a refused token, once for requests refused together', async () => {
    let token = 'good';
    const refreshToken = jest.fn(async () => (token = accepted));
    await connect({ getAccessToken: async () => token, refreshToken });
    accepted = 'newer';
    expect(await Promise.all([client!.tools(), client!.tools()])).toHaveLength(2);
    expect(await ping()).toBe('pong');
    expect(refused).toBe(2);
    expect(refreshToken).toHaveBeenCalledTimes(1);
  });

  it('reports a token the server keeps refusing', async () => {
    const refreshToken = jest.fn(async () => 'also bad');
    const error = await connect({ getAccessToken: async () => null, refreshToken }).catch((e) => e);
    expect(error.code).toBe(401);
    expect(refreshToken).toHaveBeenCalledTimes(1);
  });

  it("still takes the MCP SDK's own provider", async () => {
    await connect({
      redirectUrl: undefined, clientMetadata: { redirect_uris: [] }, clientInformation: () => undefined,
      tokens: () => ({ access_token: 'good', token_type: 'bearer' }),
      saveTokens: () => {}, redirectToAuthorization: () => {}, saveCodeVerifier: () => {}, codeVerifier: () => '',
    });
    expect(await ping()).toBe('pong');
  });
});

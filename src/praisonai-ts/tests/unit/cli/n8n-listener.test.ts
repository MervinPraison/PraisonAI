/** `createWebhookListener()`: who it answers, how long a body may be and what a caller reads when it fails. */
import http from 'http';
import { N8NIntegration } from '../../../src/cli/features/n8n-integration';
import { MAX_BODY_BYTES } from '../../../src/utils/web-server';

const handler = jest.fn();
let port: number;
let close: () => void;
let open: http.ClientRequest[] = [];

async function listen(options: { token?: string } = {}): Promise<void> {
  const servers: http.Server[] = [];
  const { createServer } = http;
  const spy = jest.spyOn(http, 'createServer').mockImplementation(((...args: any[]) => {
    servers.push((createServer as any)(...args));
    return servers[0];
  }) as any);
  ({ close } = await new N8NIntegration().createWebhookListener(0, handler, options));
  spy.mockRestore();
  if (!servers[0].listening) await new Promise((resolve) => servers[0].once('listening', resolve));
  port = (servers[0].address() as { port: number }).port;
}

interface Reply { status: number; text: string }

/** `end: false` leaves the request open, as a sender that has more to say. */
const send = (headers: http.OutgoingHttpHeaders = {}, body = '{"event":"x"}', end = true, method = 'POST') =>
  new Promise<Reply>((resolve, reject) => {
    const request = http.request({ host: '127.0.0.1', port, method, path: '/', agent: false, headers }, (response) => {
      let text = '';
      response.setEncoding('utf8').on('data', (part) => { text += part; }).on('end', () => resolve({ status: response.statusCode!, text }));
    });
    open.push(request);
    request.on('error', reject);
    if (end) request.end(body);
    else request.write(body);
  });

beforeEach(() => {
  handler.mockReset().mockImplementation(async (payload) => ({ got: payload }));
  jest.spyOn(console, 'log').mockImplementation(() => {});
});
afterEach(() => {
  open.forEach((request) => request.destroy());
  open = [];
  close();
  jest.restoreAllMocks();
});

describe('without a token', () => {
  beforeEach(() => listen());

  it('answers programs and pages of this machine', async () => {
    for (const host of [`localhost:${port}`, `127.0.0.1:${port}`, `[::1]:${port}`, `app.localhost:${port}`]) {
      expect(await send({ host })).toEqual({ status: 200, text: '{"got":{"event":"x"}}' });
      expect((await send({ host, origin: `http://${host}` })).status).toBe(200);
    }
    expect((await send({ origin: 'http://localhost:5678' })).status).toBe(200);
  });

  it.each([
    ['another site', { origin: 'https://page.example' }],
    ['a page without a name', { origin: 'null' }],
    ['a name that starts like this machine', { origin: 'http://localhost.page.example' }],
    ['another host', { host: 'page.example' }],
    ['a host that starts like this machine', { host: 'localhost.page.example' }],
    ['a host that ends like this machine', { host: 'page-localhost' }],
  ])('does not answer %s', async (_name, headers) => {
    const { status, text } = await send(headers);
    expect(status).toBe(403);
    expect(text).toMatch(/localhost.*{ token }.*Authorization: Bearer <token>/);
    expect(handler).not.toHaveBeenCalled();
  });

  it('takes POST only, from callers it answers', async () => {
    expect((await send({}, '', true, 'GET')).status).toBe(405);
    expect((await send({ host: 'page.example' }, '', true, 'GET')).status).toBe(403);
  });

  it('takes a body of up to 10 MB', async () => {
    const bodyOf = (size: number) => `"${'x'.repeat(size - 2)}"`;
    handler.mockImplementation(async (payload) => payload.length);
    expect(await send({}, bodyOf(MAX_BODY_BYTES))).toEqual({ status: 200, text: String(MAX_BODY_BYTES - 2) });
    handler.mockClear();
    // By the length it names, and by what arrives when it names none.
    expect((await send({ 'content-length': MAX_BODY_BYTES + 1 }, '"', false)).status).toBe(413);
    expect((await send({ 'transfer-encoding': 'chunked' }, bodyOf(MAX_BODY_BYTES + 1), false)).status).toBe(413);
    expect(handler).not.toHaveBeenCalled();
  });

  it('needs no content type, and says when a body is not JSON', async () => {
    expect((await send({ 'content-type': 'text/plain' })).status).toBe(200);
    expect(await send({}, '{')).toEqual({ status: 400, text: '{"error":"The request body is not valid JSON."}' });
    expect(handler).toHaveBeenCalledTimes(1);
  });

  it('keeps the reason of a failure in the log', async () => {
    const log = jest.spyOn(console, 'error').mockImplementation(() => {});
    handler.mockRejectedValue(new Error('no file /srv/orders.db for sk-0123456789abcdef'));
    expect(await send()).toEqual({ status: 500, text: '{"error":"Internal server error"}' });
    expect(String(log.mock.calls[0])).toContain('no file /srv/orders.db for [REDACTED]');
  });

  it('answers a handler that returns nothing with an empty object, which n8n can read', async () => {
    handler.mockResolvedValue(undefined);
    expect(await send()).toEqual({ status: 200, text: '{}' });
  });
});

it('with a token, the token alone decides', async () => {
  await listen({ token: 'n8n-secret' });
  const elsewhere = { host: 'hooks.example', origin: 'https://page.example' };
  expect((await send(elsewhere)).status).toBe(401);
  expect((await send({ ...elsewhere, authorization: 'Bearer n8n-secret' })).status).toBe(200);
  expect((await send({ ...elsewhere, 'x-auth-token': 'n8n-secret' })).status).toBe(200);
});

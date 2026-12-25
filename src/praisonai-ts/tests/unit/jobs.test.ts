import { runCli } from '../helpers/run-cli';
import { createServer, type IncomingHttpHeaders } from 'node:http';
import { JobsApiError, JobsClient } from '../../src/jobs';
import { executeCommand, parseArgs } from '../../src/cli';

const jobId = 'run_test';
const createdAt = '2026-01-01T00:00:00Z';
const status = {
  job_id: jobId,
  status: 'running',
  created_at: createdAt,
  progress: { percentage: 50, steps_completed: 1, steps_total: 2 },
};

function json(body: unknown, init?: ResponseInit): Response {
  return new Response(JSON.stringify(body), init);
}

describe('JobsClient', () => {
  const fetch = jest.fn<ReturnType<typeof globalThis.fetch>, Parameters<typeof globalThis.fetch>>();
  const runs = 'https://example.test/gateway/jobs/api/v1/runs';
  const client = new JobsClient({ baseUrl: 'https://example.test/gateway/jobs/', apiKey: 'test-key', fetch });

  beforeEach(() => fetch.mockReset());

  it('submits a job and forwards the idempotency header and JSON body', async () => {
    const submitted = { job_id: jobId, status: 'queued', created_at: createdAt, poll_url: runs, stream_url: runs };
    fetch.mockResolvedValueOnce(json(submitted, { status: 202, headers: { Location: runs, 'Retry-After': '2' } }));
    const request = { prompt: 'Summarize', session_id: 'session-1', idempotency_key: 'body-key' };

    await expect(client.submit(request, { idempotencyKey: 'header-key' })).resolves.toEqual({ ...submitted, location: runs, retry_after: '2' });
    const [url, init] = fetch.mock.calls[0];
    expect(String(url)).toBe(runs);
    expect(init?.method).toBe('POST');
    expect(init?.redirect).toBe('error');
    const headers = new Headers(init?.headers);
    expect(headers.get('authorization')).toBe('Bearer test-key');
    expect(headers.get('content-type')).toBe('application/json');
    expect(headers.get('idempotency-key')).toBe('header-key');
    expect(JSON.parse(String(init?.body))).toEqual(request);
  });

  it('lists jobs with encoded filters and pagination', async () => {
    const list = { jobs: [status], total: 3, page: 2, page_size: 1 };
    fetch.mockResolvedValueOnce(json(list));
    await expect(client.list({ status: 'running', sessionId: 'a+b /&', page: 2, pageSize: 1 })).resolves.toEqual(list);
    const url = new URL(String(fetch.mock.calls[0][0]));
    expect(url.origin + url.pathname).toBe(runs);
    expect(Object.fromEntries(url.searchParams)).toEqual({
      status: 'running', session_id: 'a+b /&', page: '2', page_size: '1',
    });
  });

  it('rejects a JavaScript request for session-scoped idempotency before sending it', async () => {
    // @ts-expect-error The public type also rejects this unsupported option.
    await expect(client.submit({ prompt: 'Summarize', idempotency_scope: 'session' }))
      .rejects.toThrow('does not support idempotency_scope');
    expect(fetch).not.toHaveBeenCalled();
  });

  it('gets status and result, and cancels via the dedicated POST route', async () => {
    const result = { ...status, status: 'succeeded', result: { summary: 'Done' } };
    const cancelled = { ...status, status: 'cancelled' };
    fetch.mockResolvedValueOnce(json(status)).mockResolvedValueOnce(json(result)).mockResolvedValueOnce(json(cancelled));

    await expect(client.getStatus('run/a?b')).resolves.toEqual(status);
    await expect(client.getResult<{ summary: string }>(jobId)).resolves.toEqual(result);
    await expect(client.cancel(jobId)).resolves.toEqual(cancelled);
    expect(fetch.mock.calls.map(([url, init]) => [String(url), init?.method, init?.body])).toEqual([
      [`${runs}/run%2Fa%3Fb`, 'GET', undefined],
      [`${runs}/${jobId}/result`, 'GET', undefined],
      [`${runs}/${jobId}/cancel`, 'POST', undefined],
    ]);
  });

  it('omits authentication when no API key is configured', async () => {
    fetch.mockResolvedValueOnce(json({ jobs: [], total: 0, page: 1, page_size: 20 }));
    await new JobsClient({ fetch }).list();
    expect(String(fetch.mock.calls[0][0])).toBe('http://127.0.0.1:8005/api/v1/runs');
    expect(new Headers(fetch.mock.calls[0][1]?.headers).has('authorization')).toBe(false);
  });

  it('keeps the HTTP deadline active until the response body is read', async () => {
    const boundedClient = new JobsClient({ fetch, requestTimeoutMs: 20 });
    fetch.mockImplementationOnce(async (_url, init) => {
      const response = json(status);
      jest.spyOn(response, 'json').mockImplementationOnce(() => new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(init.signal?.reason), { once: true });
      }));
      return response;
    });

    await expect(boundedClient.getStatus(jobId)).rejects.toMatchObject({ name: 'TimeoutError' });
  });

  it('requires an HTTP endpoint and a positive request timeout', () => {
    expect(() => new JobsClient({ baseUrl: 'file:///local' })).toThrow('HTTP(S) Jobs server URL');
    expect(() => new JobsClient({ baseUrl: 'https://jobs.example.test?filter=running' })).toThrow('HTTP(S) Jobs server URL');
    expect(() => new JobsClient({ requestTimeoutMs: 0 })).toThrow('Jobs requestTimeoutMs');
  });

  it('preserves HTTP status, FastAPI details, and Retry-After', async () => {
    const validation = [{ loc: ['body', 'prompt'], msg: 'Field required', type: 'missing' }];
    fetch.mockResolvedValueOnce(json({ detail: 'Job is not complete' }, { status: 409 }));
    fetch.mockResolvedValueOnce(json({ detail: validation }, { status: 422 }));
    fetch.mockResolvedValueOnce(new Response('Unavailable', { status: 503, headers: { 'Retry-After': '7' } }));

    await expect(client.getResult(jobId)).rejects.toBeInstanceOf(JobsApiError);
    await expect(client.submit({ prompt: '' })).rejects.toMatchObject({ status: 422, detail: validation });
    await expect(client.list()).rejects.toMatchObject({
      status: 503, detail: 'Unavailable', retryAfter: '7', message: 'Jobs API returned HTTP 503: Unavailable',
    });
  });
});

describe('jobs remote CLI', () => {
  afterEach(() => jest.restoreAllMocks());

  it.each([
    { args: ['submit'], message: 'A prompt is required' },
    { args: ['status'], message: 'A job ID is required' },
    { args: ['result'], message: 'A job ID is required' },
    { args: ['cancel'], message: 'A job ID is required' },
    { args: ['unknown'], message: 'Unknown remote jobs command: unknown' },
    { args: ['list', '--page', '0'], message: '--page must be a positive integer' },
    { args: ['list', '--page-size', '101'], message: '--page-size must be an integer from 1 to 100' },
    { args: ['list', '--page'], message: '--page requires a value' },
  ])('reports invalid remote jobs arguments for $args', async ({ args, message }) => {
    const fetch = jest.spyOn(globalThis, 'fetch').mockImplementation(async () => json(status));
    const log = jest.spyOn(console, 'log').mockImplementation(() => {});
    const error = jest.spyOn(console, 'error').mockImplementation(() => {});
    const exited = new Error('CLI exited');
    const exit = jest.spyOn(process, 'exit').mockImplementation(() => { throw exited; });
    const argv = ['jobs', 'remote', ...args, '--server-url', 'https://example.test'];

    await expect(executeCommand(parseArgs(argv))).rejects.toBe(exited);
    expect(exit).toHaveBeenLastCalledWith(2);
    expect(error).toHaveBeenCalledWith(`Error: ${message}`);

    await expect(executeCommand(parseArgs([...argv, '--json']))).rejects.toBe(exited);
    expect(exit).toHaveBeenLastCalledWith(2);
    expect(JSON.parse(log.mock.calls.at(-1)![0])).toMatchObject({
      success: false,
      error: { code: 'INVALID_ARGUMENTS', message },
    });
    expect(fetch).not.toHaveBeenCalled();
  });

  it('sends the full prompt, idempotency header, filters and pagination over HTTP', async () => {
    const requests: { url: string | undefined; headers: IncomingHttpHeaders; body: string }[] = [];
    const server = createServer(async (request, response) => {
      request.setEncoding('utf8');
      let body = '';
      for await (const chunk of request) body += chunk;
      requests.push({ url: request.url, headers: request.headers, body });
      response.setHeader('Content-Type', 'application/json');
      response.end(JSON.stringify({ job_id: jobId }));
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    try {
      const address = server.address();
      if (!address || typeof address === 'string') throw new Error('Expected TCP server address');
      const connection = ['--server-url', `http://127.0.0.1:${address.port}`];
      jest.spyOn(console, 'log').mockImplementation(() => {});
      await executeCommand(parseArgs([
        'jobs', 'remote', 'submit', '--json', 'Summarize', 'this', 'report', '--idempotency-key', 'report-42', ...connection
      ]));
      await executeCommand(parseArgs([
        'jobs', 'remote', 'list', '--status', 'running', '--session-id', 'team a',
        '--page', '2', '--page-size', '50', ...connection
      ]));

      expect(JSON.parse(requests[0].body)).toEqual({ prompt: 'Summarize this report' });
      expect(requests[0].headers['idempotency-key']).toBe('report-42');
      expect(requests[1].url).toBe('/api/v1/runs?status=running&session_id=team+a&page=2&page_size=50');
    } finally {
      await new Promise<void>((resolve, reject) => {
        server.close((error) => error ? reject(error) : resolve());
        server.closeAllConnections();
      });
    }
  });

  it('says which server a remote command could not reach', async () => {
    const free = createServer();
    await new Promise<void>((resolve) => free.listen(0, '127.0.0.1', resolve));
    const url = `http://127.0.0.1:${(free.address() as { port: number }).port}`;
    await new Promise((resolve) => free.close(resolve));
    const { code, err } = await runCli('jobs', 'remote', 'submit', 'Summarize', '--server-url', url);
    expect(code).toBe(4);
    expect(err).toContain(`Could not reach a Jobs server at ${url} (ECONNREFUSED). Start one there, or give its address with --server-url or PRAISONAI_JOBS_URL.`);
  });

  it('routes remote commands through JobsClient and keeps jobs list local', async () => {
    const fetch = jest.spyOn(globalThis, 'fetch').mockImplementation(async () => json(status));
    const log = jest.spyOn(console, 'log').mockImplementation(() => {});
    const env = { ...process.env };
    delete env.PRAISONAI_JOBS_API_KEY;
    jest.replaceProperty(process, 'env', env);
    const connection = ['--server-url', 'https://example.test/jobs', '--json'];
    const runs = 'https://example.test/jobs/api/v1/runs';
    const cases = [
      { args: ['submit', '-v', 'Summarize this report'], url: runs, method: 'POST' },
      { args: ['list'], url: runs, method: 'GET' },
      { args: ['list', '--status', 'running'], url: `${runs}?status=running`, method: 'GET' },
      { args: ['status', jobId], url: `${runs}/${jobId}`, method: 'GET' },
      { args: ['result', jobId], url: `${runs}/${jobId}/result`, method: 'GET' },
      { args: ['cancel', jobId], url: `${runs}/${jobId}/cancel`, method: 'POST' },
    ];

    for (const { args } of cases) {
      await executeCommand(parseArgs(['jobs', 'remote', ...args, ...connection]));
    }
    expect(fetch.mock.calls.map(([url, init]) => ({
      url: String(url), method: init?.method
    }))).toEqual(cases.map(({ url, method }) => ({ url, method })));
    expect(new Headers(fetch.mock.calls[0][1]?.headers).has('authorization')).toBe(false);
    expect(JSON.parse(String(fetch.mock.calls[0][1]?.body))).toEqual({ prompt: 'Summarize this report' });
    expect(log).toHaveBeenLastCalledWith(JSON.stringify(status));

    await executeCommand(parseArgs(['jobs', 'list', '--json']));
    expect(fetch).toHaveBeenCalledTimes(cases.length);
    expect(JSON.parse(log.mock.calls.at(-1)![0])).toEqual({ success: true, jobs: [] });
  });
});

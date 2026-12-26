/**
 * Puts `answer` in the place of the network: the SDK's real client sends its
 * request, and what `answer` returns comes back as the JSON body. An error with a
 * `status` becomes that HTTP error; any other error is a failed connection.
 */
export interface SentRequest {
  url: string;
  headers: Record<string, string>;
  body: any;
}

export function fakeFetch(answer: (body: any, request: SentRequest) => unknown): { sent: SentRequest[]; restore(): void } {
  const realFetch = globalThis.fetch;
  const sent: SentRequest[] = [];
  globalThis.fetch = (async (url: any, init: any) => {
    init.signal?.throwIfAborted();
    const request = { url: String(url), headers: Object.fromEntries(new Headers(init.headers)), body: JSON.parse(init.body) };
    sent.push(request);
    try {
      return Response.json(await answer(request.body, request));
    } catch (error: any) {
      if (!error?.status) throw error;
      return Response.json({ error: { message: error.message } }, { status: error.status, headers: error.headers });
    }
  }) as typeof fetch;
  return { sent, restore: () => { globalThis.fetch = realFetch; } };
}

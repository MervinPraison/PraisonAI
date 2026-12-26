/**
 * A `fetch` for `createOpenAICompatible({ includeUsage: true })`, which asks every
 * stream for its token counts. Some servers refuse a request that does: they get
 * it again without, and so do all that follow. Those streams stay uncounted.
 */
export function withStreamUsage(fetchImpl: typeof fetch = (...args) => globalThis.fetch(...args)): typeof fetch {
  let refused = false;
  return async (input, init) => {
    if (typeof init?.body !== 'string' || !init.body.includes('"stream_options"')) return fetchImpl(input, init);
    const uncounted = () => {
      const { stream_options: _, ...body } = JSON.parse(init.body as string);
      return fetchImpl(input, { ...init, body: JSON.stringify(body) });
    };
    if (refused) return uncounted();
    const response = await fetchImpl(input, init);
    if (response.status !== 400 && response.status !== 422) return response;
    // It says so, or answers without the usual `error` field, as vLLM before 0.4.3 and FastAPI servers do.
    const said = await response.clone().text();
    if (/"error"\s*:/.test(said) && !/stream_options|include_usage/i.test(said)) return response;
    const second = await uncounted();
    refused = second.ok;
    return second;
  };
}

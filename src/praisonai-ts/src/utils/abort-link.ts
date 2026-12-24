/**
 * A signal for one run that follows `source`. Everything in the run listens to
 * the linked signal, and `unlink()` takes the only listener off `source` again,
 * so one long-lived signal can serve any number of runs. (HTTP clients do not
 * all remove the listeners they add.)
 */
export interface AbortLink {
  signal: AbortSignal;
  abort(reason?: unknown): void;
  unlink(): void;
}

export function linkAbortSignal(source: AbortSignal | undefined): AbortLink {
  const controller = new AbortController();
  const follow = () => controller.abort(source!.reason);
  if (source?.aborted) follow();
  else source?.addEventListener('abort', follow, { once: true });
  return {
    signal: controller.signal,
    abort: (reason) => controller.abort(reason),
    unlink: () => source?.removeEventListener('abort', follow),
  };
}

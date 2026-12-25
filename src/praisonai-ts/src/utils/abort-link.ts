/**
 * A signal for one run that follows every `source`. Everything in the run listens
 * to the linked signal, and `unlink()` takes the only listener off each source again,
 * so one long-lived signal can serve any number of runs. (HTTP clients do not
 * all remove the listeners they add.)
 */
export interface AbortLink {
  signal: AbortSignal;
  abort(reason?: unknown): void;
  unlink(): void;
}

export function linkAbortSignal(...sources: Array<AbortSignal | undefined>): AbortLink {
  const controller = new AbortController();
  const undo: Array<() => void> = [];
  for (const source of sources) {
    if (!source) continue;
    const follow = () => controller.abort(source.reason);
    if (source.aborted) {
      follow();
      continue;
    }
    source.addEventListener('abort', follow, { once: true });
    undo.push(() => source.removeEventListener('abort', follow));
  }
  return {
    signal: controller.signal,
    abort: (reason) => controller.abort(reason),
    unlink: () => undo.forEach((remove) => remove()),
  };
}

type Flush = () => unknown;

const pending = new Set<Flush>();
let listening = false;

function flushAll(): void {
  listening = false;
  const flushes = [...pending];
  // Once each: a flush that keeps failing must not keep the process alive.
  pending.clear();
  for (const flush of flushes) {
    // Losing buffered data is not worth failing an otherwise finished program.
    void (async () => flush())().catch(() => {});
  }
}

/**
 * Run `flush` when the process has no other work left. For background timers
 * that are `unref`ed, so that a program can end without losing what they
 * would have written. Returns a function that cancels it.
 */
export function flushBeforeExit(flush: Flush): () => void {
  if (typeof process === 'undefined' || typeof process.once !== 'function') return () => {};
  pending.add(flush);
  if (!listening) {
    listening = true;
    process.once('beforeExit', flushAll);
  }
  return () => { pending.delete(flush); };
}

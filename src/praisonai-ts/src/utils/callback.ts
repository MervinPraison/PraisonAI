/**
 * Call a function of the user whose result nobody waits for. What goes wrong, at
 * once or later as a rejected promise, is told to `failed`: without that, an
 * `async` callback that rejects ends the whole program.
 */
export function callAndForget(call: () => unknown, failed: (error: unknown) => void): void {
  try {
    ignoreResult(call(), failed);
  } catch (error) {
    failed(error);
  }
}

/** The same for a result that is there already. */
export function ignoreResult(result: unknown, failed: (error: unknown) => void): void {
  if (typeof (result as PromiseLike<unknown> | undefined)?.then === 'function') void Promise.resolve(result).catch(failed);
}

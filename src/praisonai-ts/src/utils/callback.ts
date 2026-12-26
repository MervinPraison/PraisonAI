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

/**
 * The same for a result that is there already. Only for a real promise, also one of
 * another realm: `.then()` of a query builder would start the query.
 */
export function ignoreResult(result: unknown, failed: (error: unknown) => void): void {
  if (result instanceof Promise || (result as Promise<unknown> | undefined)?.[Symbol.toStringTag] === 'Promise') {
    void Promise.resolve(result).catch(failed);
  }
}

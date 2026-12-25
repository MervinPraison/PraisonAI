/**
 * Makes the first two waits between tries (375 to 1000 ms) pass at once, until the returned function is called.
 * Any other timer keeps its length, so a wait that grew too long still holds its test up.
 */
export function quickBackOff(): () => void {
  const real = setTimeout;
  const spy = jest.spyOn(globalThis, 'setTimeout').mockImplementation(((fn: () => void, ms?: number, ...args: unknown[]) =>
    real(fn, ms !== undefined && ms >= 375 && ms <= 1000 ? 1 : ms, ...(args as []))) as typeof setTimeout);
  return () => spy.mockRestore();
}

/** The longest delay a timer accepts (2^31 - 1 ms, about 24.8 days). Node runs longer ones after 1 ms. */
export const MAX_TIMER_MS = 2 ** 31 - 1;

/** A delay that is safe for `setTimeout`/`setInterval`: anything longer waits as long as a timer can. */
export function timerDelay(ms: number): number {
  return ms > MAX_TIMER_MS ? MAX_TIMER_MS : ms;
}

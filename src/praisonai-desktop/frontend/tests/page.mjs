/**
 * Waiting for the page without waiting for the clock.
 *
 * Every engine reply in these suites is a stub that answers at once, so what a
 * click sets off is a chain of promises and zero-delay timers. Letting the
 * event loop turn a few times runs that chain to its end however slow the
 * machine is; a fixed 100 ms sleep only guessed at it. The page has no timer
 * of its own between 1 ms and the 160 ms search debounce, so a longer sleep
 * would not have seen anything more. Tests that depend on a real delay -- that
 * debounce, a poll, a stub with `delayMs` -- still sleep for it.
 */
import { after } from 'node:test';

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Let everything already set in motion finish. */
export async function quiet() {
  for (let i = 0; i < 12; i++) await sleep(1);
}

/** Wait for `ready()`, for at most about two seconds. */
export async function until(ready) {
  for (let i = 0; i < 400 && !ready(); i++) await sleep(5);
}

// Closing a page cancels its timers. A toast left up would otherwise hold the
// process open for 2.6 s after the last test.
const pages = new Set();
after(() => { for (const page of pages) page.close(); });

/** Wait for the page to load and `ready(document)` to hold, then go quiet. */
export async function pageReady(window, ready) {
  pages.add(window);
  const { document } = window;
  await until(() => document.readyState === 'complete' && ready(document));
  await quiet();
}

/** The composer is enabled only once the engine has reported ready. */
export const composerReady = (doc) => doc.getElementById('p')?.disabled === false;

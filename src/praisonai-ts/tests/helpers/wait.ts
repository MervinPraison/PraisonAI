/**
 * Waiting that does not depend on how fast the machine is. CI is slow and uneven, so a test
 * waits for the event itself; a clock only ends a wait that a fault would make endless.
 */

/** How long a test waits for what has to happen. Shorter than the limit of a test, which cannot say what was missing. */
export const PATIENCE_MS = 20_000;

export const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/** Asks again and again until `find` gives something, and returns that. */
export async function until<T>(find: () => T | Promise<T>, what: string = String(find)): Promise<NonNullable<T>> {
  for (const end = Date.now() + PATIENCE_MS; ;) {
    const found = await find();
    if (found) return found as NonNullable<T>;
    if (Date.now() > end) throw new Error(`This never happened: ${what}`);
    await sleep(5);
  }
}

/**
 * For work that has to overlap: each call waits until `count` of them have begun, later ones do not wait.
 * If the work runs one after the other, the first call never goes on, and the time limit of the test says so.
 */
export function together(count: number): () => Promise<void> {
  let open!: () => void;
  const all = new Promise<void>((resolve) => { open = resolve; });
  let begun = 0;
  return () => {
    if (++begun >= count) open();
    return all;
  };
}

/**
 * Milliseconds that the processor spent on `work`. Other programs do not add to it, as they do to the time on a
 * clock. For work whose cost must not grow with the square of its input: give it so much that the square takes minutes.
 */
export async function processorTime(work: () => unknown): Promise<number> {
  const before = process.cpuUsage();
  await work();
  const { user, system } = process.cpuUsage(before);
  return (user + system) / 1000;
}

export interface Alarm {
  /** How many timers of this length were started so far. */
  readonly started: number;
  /** Waits until one of them is running, and lets its time be up. */
  ring(): Promise<void>;
  restore(): void;
}

/**
 * Takes the timers of exactly `ms` off the clock: they go off when the test calls `ring()`. With it a time limit runs
 * out while the thing it limits is really at work, and not before that on a slow machine.
 */
export function alarm(ms: number): Alarm {
  const { setTimeout: start, clearTimeout: stop } = globalThis;
  const running = new Map<unknown, () => void>();
  let started = 0;
  const starts = jest.spyOn(globalThis, 'setTimeout').mockImplementation(((run: (...args: unknown[]) => void, delay?: number, ...args: unknown[]) => {
    if (delay !== ms) return start(run, delay, ...args);
    started++;
    // A real timer, so that whoever holds it can use it as one.
    const timer = start(() => undefined, 2 ** 31 - 1);
    timer.unref?.();
    running.set(timer, () => run(...args));
    return timer;
  }) as typeof setTimeout);
  const stops = jest.spyOn(globalThis, 'clearTimeout').mockImplementation((timer) => {
    running.delete(timer);
    stop(timer);
  });
  return {
    get started() { return started; },
    async ring() {
      await until(() => running.size, `a timer of ${ms} ms`);
      const due = [...running];
      for (const [timer, run] of due) {
        // One that goes off may stop another.
        if (!running.delete(timer)) continue;
        stop(timer as NodeJS.Timeout);
        run();
      }
    },
    restore() {
      starts.mockRestore();
      stops.mockRestore();
    },
  };
}

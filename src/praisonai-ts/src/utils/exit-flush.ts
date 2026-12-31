type Flush = () => unknown;

export interface ExitFlush {
  /** Something changed: flush again when the process has no other work left. */
  arm(): void;
  cancel(): void;
}

/** Changes made while the program ends are flushed too, but a flush that causes a change itself must not keep it alive. */
const MAX_ROUNDS = 10;

const pending = new Set<Flush>();
let listening = false;
let rounds = 0;

function flushAll(): void {
  const flushes = [...pending];
  // Once each: a flush that keeps failing must not keep the process alive.
  pending.clear();
  for (const flush of flushes) {
    // Losing buffered data is not worth failing an otherwise finished program.
    void (async () => flush())().catch(() => {});
  }
}

function onBeforeExit(): void {
  // After the other listeners, so that what they add is included.
  process.nextTick(() => {
    rounds++;
    flushAll();
    // And after their promise callbacks, which run before the next tick. An
    // immediate would give a program with nothing to save a second `beforeExit`.
    queueMicrotask(() => process.nextTick(() => {
      listening = false;
      flushAll();
    }));
  });
}

/**
 * Run `flush` when the process has no other work left. For background timers
 * that are `unref`ed, so that a program can end without losing what they
 * would have written. It runs once; call `arm()` for every later change.
 */
export function flushBeforeExit(flush: Flush): ExitFlush {
  let active = typeof process !== 'undefined' && typeof process.once === 'function';
  const arm = () => {
    if (!active || rounds >= MAX_ROUNDS) return;
    pending.add(flush);
    if (listening) return;
    listening = true;
    process.once('beforeExit', onBeforeExit);
  };
  arm();
  return { arm, cancel: () => { active = false; pending.delete(flush); } };
}

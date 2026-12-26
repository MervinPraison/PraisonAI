/**
 * A rejection that nobody handles ends a Node program, and jest fails the test
 * that left it. Node reports it only after the promise callbacks of the current
 * turn: wait for that at the end of such a test. Also works with fake timers.
 */
export async function reportUnhandledRejections(): Promise<void> {
  const { setImmediate } = jest.requireActual<typeof import('timers')>('timers');
  for (let turn = 0; turn < 3; turn++) await new Promise((done) => setImmediate(done));
}

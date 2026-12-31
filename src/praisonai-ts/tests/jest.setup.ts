// Only a test that hangs takes this long. A slow machine needs seconds for what takes a tenth here.
jest.setTimeout(30_000);

// Provide a dummy key, so that a client can be made. Suites doing real API
// calls override this themselves.
if (!process.env.OPENAI_API_KEY) {
  process.env.OPENAI_API_KEY = 'test-key-not-real';
}

// The SDK sends its requests with `fetch`, so the fake `openai` package does not
// stop them. A test that forgot its local server must not spend money.
if (!/[\\/]tests[\\/]live[\\/]/.test(expect.getState().testPath ?? '')) {
  const realFetch = globalThis.fetch;
  globalThis.fetch = (input, init) => {
    if (!/^https:\/\/api\.openai\.com\//.test(String((input as Request)?.url ?? input))) return realFetch(input, init);
    return Promise.reject(new Error('This test tried to send a request to OpenAI. Give it a server of tests/helpers.'));
  };
}

// This package has an AGENTS.md of its own, which agents would read here.
process.env.PRAISONAI_INSTRUCTION_FILES ??= 'false';

// Global test setup can go here
beforeAll(() => {
  // Setup any global test environment
});

afterAll(() => {
  // Cleanup any global test environment
});

// All test files of a worker share one process, and an AsyncLocalStorage that one of them leaves on would show in
// the next (`async-store-idle.test.ts`). Some stay on on purpose, such as that of the approvals in a chat.
const { AsyncLocalStorage } = jest.requireActual<typeof import('async_hooks')>('async_hooks');
const used = new Set<{ disable(): void }>();
const { run } = AsyncLocalStorage.prototype;
beforeAll(() => {
  AsyncLocalStorage.prototype.run = function (this: InstanceType<typeof AsyncLocalStorage>, ...args: any[]) {
    used.add(this);
    return (run as any).apply(this, args);
  } as typeof run;
});
afterAll(() => {
  AsyncLocalStorage.prototype.run = run;
  used.forEach((store) => store.disable());
});

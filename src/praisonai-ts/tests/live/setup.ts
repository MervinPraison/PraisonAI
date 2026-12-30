/** Runs before each live test file: puts the spending limit into `fetch`. */
import { startStandIn, STAND_IN_KEY } from './stand-in';
import { beginTest, endTest, runLedger, testName } from './live-agent';
import { cappedFetch, PROVIDERS } from './spending';

// One worker: two that write to the ledger at once could cross the limit together.
if (process.env.JEST_WORKER_ID !== '1') throw new Error('The live tests run in one worker. Leave out -w and --maxWorkers.');

// Addresses of the caller's shell would lead past the providers.
for (const name of ['OPENAI_BASE_URL', 'ANTHROPIC_BASE_URL', 'PRAISONAI_BACKEND']) delete process.env[name];

const uncounted = ['integrate.api.nvidia.com'];
const realFetch = globalThis.fetch;

if (process.env.LIVE_TEST_STAND_IN === '1') {
  // A real key never reaches the stand-ins, and no request leaves the machine.
  for (const { keys } of Object.values(PROVIDERS)) keys.forEach((name, i) => { process.env[name] = i ? '' : STAND_IN_KEY; });
  delete process.env.NVIDIA_API_KEY;
  let standIn: Awaited<ReturnType<typeof startStandIn>>;
  let before = 0;
  beforeAll(async () => {
    standIn = await startStandIn(realFetch);
    before = runLedger().total();
    globalThis.fetch = cappedFetch(standIn.fetch, { ledger: runLedger(), test: testName });
  });
  afterAll(async () => {
    await standIn.close();
    // The stand-ins know what they would have billed.
    const counted = runLedger().total() - before;
    if (standIn.bill() > counted + 1e-9) throw new Error(`The stand-ins billed $${standIn.bill()}, but only $${counted} was counted.`);
  });
} else {
  globalThis.fetch = cappedFetch(realFetch, { ledger: runLedger(), test: testName, uncounted });
}

jest.setTimeout(60_000);
jest.retryTimes(1, { logErrorsBeforeRetry: true });
beforeEach(beginTest);
afterEach(endTest);

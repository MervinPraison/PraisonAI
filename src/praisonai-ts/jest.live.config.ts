import type { Config } from '@jest/types';
import * as os from 'node:os';
import * as path from 'node:path';
import config from './jest.config';

/**
 * `npm run test:live`: tests that ask real providers, and cost a little money.
 * `npm test` never runs them. A provider without a key is skipped, and named.
 *
 *   LIVE_TEST_PROVIDER   all (default), openai, anthropic or google
 *   LIVE_TEST_BUDGET     US dollars for the run, 0.25 at most (default)
 *   LIVE_TEST_STAND_IN   1: ask local servers instead, without a key or money
 */
process.env.LIVE_TESTS = '1';
process.env.LIVE_TEST_LEDGER ??= path.join(os.tmpdir(), `praisonai-live-${process.pid}-${Date.now()}.jsonl`);

const liveConfig: Config.InitialOptions = {
  ...config,
  // Without the folder tests/__mocks__, whose fake `openai` package answers by itself.
  roots: ['<rootDir>/tests/live'],
  testPathIgnorePatterns: ['/node_modules/'],
  setupFilesAfterEnv: [...(config.setupFilesAfterEnv ?? []), '<rootDir>/tests/live/setup.ts'],
  reporters: ['<rootDir>/tests/live/reporter.js'],
  maxWorkers: 1,
};

export default liveConfig;

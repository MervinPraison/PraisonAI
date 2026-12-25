import { Agent } from '../../../src/core';

// What a bundled page meets when its connection is gone: the file with this module cannot be fetched.
jest.mock('../../../src/observability/redact', () => {
  throw new Error('Failed to fetch dynamically imported module: redact.js');
});

test('a page that lost its connection is told so, not that a file of the SDK is missing', async () => {
  const logged = jest.spyOn(console, 'error').mockImplementation(() => {});
  const agent = new Agent({
    llm: { model: 'gpt-4o-mini', apiKey: 'sk-dummy', baseURL: 'http://127.0.0.1:1/v1' },
    retry: { maxRetries: 0 }, verbose: false,
  });

  await expect(agent.chat('hi')).rejects.toThrow(/connection error/i);
  // Without the module that takes keys out, the details stay out of the log.
  expect(logged.mock.calls.map(String).join()).toContain('Error in');
  expect(logged.mock.calls.map(String).join()).not.toContain('sk-dummy');
});

import { Agent } from '../../../src';
import { resetParityNotices } from '../../../src/utils/parity-notice';

/** Python's names, and those of older pages, had no effect and nobody was told. */
it.each([
  ['execution', { maxIter: 5 }, 'maxIterations'], ['caching', true, 'cache: true'],
  ['maxIter', 5, 'maxIterations'], ['criteria', 'Be brief', 'guardrails'],
])('says what to write in place of %s', (name, value, right) => {
  const before = process.env.PRAISONAI_PARITY_SILENT;
  delete process.env.PRAISONAI_PARITY_SILENT;
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  try {
    resetParityNotices();
    new Agent({ instructions: 'x', [name]: value } as any);
    expect(warn.mock.calls.flat().join('\n')).toMatch(new RegExp(`"${name}".*${right}`));
  } finally {
    warn.mockRestore();
    if (before !== undefined) process.env.PRAISONAI_PARITY_SILENT = before;
  }
});

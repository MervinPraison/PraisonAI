import { Agent } from '../../../../src/agent/simple';

it('says which settings of an option nothing reads', async () => {
  delete process.env.PRAISONAI_PARITY_SILENT;
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const told = async (options: Record<string, unknown>) => {
    warn.mockClear();
    new Agent({ instructions: 'x', verbose: false, ...options });
    await new Promise((resolve) => setTimeout(resolve, 5));
    return warn.mock.calls.flat().join('\n');
  };
  expect(await told({ toolConfig: { timeoutMs: 5, retryPolicy: { attempts: 2 } } })).toMatch(/toolConfig: nothing reads timeoutMs[\s\S]*retryPolicy: nothing reads attempts|retryPolicy[\s\S]*toolConfig: nothing/);
  const misspelled = await told({ autonomy: { level: 'suggest', maxIteration: 5, trackChanges: false, sandbox: undefined } });
  expect(misspelled).toContain('autonomy: nothing reads maxIteration.');
  const listed = misspelled.split('Valid fields: ')[1].split(', ');
  expect(listed).toEqual([...new Set(listed)]);
  expect(listed).not.toContain('trackChanges'); // it has no effect here
  expect(await told({ reflection: { iterations: 2 } })).toContain('reflection: nothing reads iterations.');
  expect(await told({ learn: { mode: 'agentic', store: './x' } })).toContain('learn: nothing reads store.');
  expect(await told({
    toolConfig: { output_limit: 5, retry_policy: { max_attempts: 2 } }, autonomy: { max_iterations: 5 }, reflection: { min_iterations: 1 }, learn: { mode: 'agentic', nudge_min_tool_iters: 2 },
  })).toBe('');
  warn.mockRestore();
});

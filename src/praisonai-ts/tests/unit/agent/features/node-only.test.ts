import { loadNodeOnly } from '../../../../src/agent/features/node-only';

it('loads a module of the SDK, and says what to do when a bundle does not hold it', async () => {
  const { FileHistory } = await loadNodeOnly<typeof import('../../../../src/snapshot/file-history')>('snapshot/file-history');
  expect(typeof FileHistory).toBe('function');
  await expect(loadNodeOnly('snapshot/not-there')).rejects.toThrow(/snapshot\/not-there needs Node.*serverExternalPackages/);
});

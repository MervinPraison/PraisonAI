import { MemoryPostgresAdapter, PostgresSessionStorage } from '../../../src/db/postgres';

it('PostgresSessionStorage reads no messages for a limit of 0 or less', async () => {
  const storage = new PostgresSessionStorage(new MemoryPostgresAdapter());
  await storage.createSession('s');
  for (const id of ['1', '2']) await storage.addMessage('s', { id, role: 'user', content: id });
  expect(await storage.getMessages('s')).toHaveLength(2);
  for (const none of [0, -1, NaN]) expect(await storage.getMessages('s', none)).toEqual([]);
});

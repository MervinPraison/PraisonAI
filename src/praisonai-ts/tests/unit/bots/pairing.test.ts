import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { PairingStore } from '../../../src/bots/pairing';

let dir: string;
beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pairing-')); });
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

it('a code made by one process is approved by another, once', async () => {
  const bot = new PairingStore({ storeDir: dir });
  const cli = new PairingStore({ storeDir: dir });
  const code = await bot.generateCode('telegram', '42');
  expect(await bot.generateCode('telegram', '42')).toBe(code);
  expect(cli.listPending()).toEqual([{ channelId: '42', channelType: 'telegram', createdAt: expect.any(Number) }]);
  expect(await cli.approve('discord', code)).toBeNull();
  expect(await cli.approve('telegram', code.toLowerCase())).toMatchObject({ channelId: '42' });
  expect(await cli.approve('telegram', code)).toBeNull();
  expect(bot.isPaired('42', 'telegram')).toBe(true);
  expect(await cli.revoke('42', 'telegram')).toBe(true);
  expect(bot.isPaired('42', 'telegram')).toBe(false);
});

it('refuses every code of a platform after five wrong ones', async () => {
  const store = new PairingStore({ storeDir: dir });
  const code = await store.generateCode('slack', 'U1');
  for (let i = 0; i < 5; i++) expect(await store.approve('slack', 'AAAAAAAA')).toBeNull();
  expect(await store.approve('slack', code)).toBeNull();
});

it('limits waiting requests, drops expired ones and keeps the secret private', async () => {
  const store = new PairingStore({ storeDir: dir, maxPending: 1, codeTtl: 60 });
  await store.generateCode('slack', 'U1');
  await expect(store.generateCode('slack', 'U2')).rejects.toThrow('Too many pairing requests');
  const later = Date.now() + 61_000;
  const clock = jest.spyOn(Date, 'now').mockImplementation(() => later);
  await store.generateCode('slack', 'U2');
  expect(store.listPending()).toHaveLength(1);
  clock.mockRestore();
  // Windows has no such bits: there the folder of the user keeps others out.
  if (process.platform !== 'win32') for (const file of ['.gateway_secret', 'pairing.json']) expect(fs.statSync(path.join(dir, file)).mode & 0o077).toBe(0);
  expect(JSON.stringify(new PairingStore({ secret: 'top' }))).not.toContain('top');
});

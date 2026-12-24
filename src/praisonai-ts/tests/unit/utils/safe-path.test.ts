import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { PersonaStore } from '../../../src/memory/learn/stores';
import { resolveInside } from '../../../src/utils/safe-path';

describe('resolveInside', () => {
  it.each(['alice', 'team/alice', 'alice@example.com', 'auth0|12', 'a..b', 'DOMAIN\\alice'])('accepts %j', (name) => {
    expect(resolveInside('/base', 'private', name)).toBe(path.join('/base', 'private', name));
  });

  it.each(['..', '.', '', '  ', '../x', '../shared/bob', 'a/../../x', 'a/../bob', '..\\x', 'a\0b'])('refuses %j', (name) => {
    expect(() => resolveInside('/base', 'private', name)).toThrow(/must stay inside/);
  });
});

describe('learn store folder', () => {
  const saved = process.env.PRAISONAI_HOME;
  let home: string;
  beforeEach(() => {
    home = fs.mkdtempSync(path.join(os.tmpdir(), 'learn-'));
    process.env.PRAISONAI_HOME = path.join(home, 'data');
  });
  afterEach(() => {
    if (saved === undefined) delete process.env.PRAISONAI_HOME;
    else process.env.PRAISONAI_HOME = saved;
    fs.rmSync(home, { recursive: true, force: true });
  });

  it('is created below the learn folder for a normal user id', () => {
    const store = new PersonaStore({ userId: 'team/alice' });
    expect(store.storePath).toBe(path.join(home, 'data', 'learn', 'private', 'team', 'alice', 'persona.json'));
  });

  it('is refused, and not created, for a user id that leaves it', () => {
    expect(() => new PersonaStore({ userId: '../../../outside' })).toThrow(/must stay inside/);
    expect(fs.existsSync(path.join(home, 'outside'))).toBe(false);
  });
});

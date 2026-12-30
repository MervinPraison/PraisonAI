/**
 * better-sqlite3 is there, but its native part is not (`npm install --ignore-scripts`),
 * or it was built for another version of Node. Only opening a file shows that.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { PersonaStore, SQLiteLearnBackend } from '../../../src/memory/learn';
import { removeFolder } from '../../helpers/remove-folder';

let failure: Error;
jest.mock('better-sqlite3', () => function Database() { throw failure; });

const [major, minor] = process.versions.node.split('.').map(Number);
const onNodeWithSqlite = major > 22 || (major === 22 && minor >= 13) ? it : it.skip;

describe('the learn store with a better-sqlite3 that cannot open a file', () => {
  let dir: string;
  beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-sqlite-')); });
  afterEach(() => removeFolder(dir));

  const unbuilt = new Error('Could not locate the bindings file. Tried: ...');
  const otherNode = Object.assign(new Error('was compiled against a different Node.js version'), { code: 'ERR_DLOPEN_FAILED' });

  onNodeWithSqlite.each([['not built', unbuilt], ['built for another Node', otherNode]])('%s: saves to the file with Node\'s own SQLite', (_why, error) => {
    failure = error;
    const file = path.join(dir, 'new', 'learn.db');
    const first = new SQLiteLearnBackend(file);
    first.save('persona', { likes: 'tea' });
    first.close();
    const again = new SQLiteLearnBackend(file);
    expect(again.load('persona')).toEqual({ likes: 'tea' });
    again.close();
  });

  onNodeWithSqlite.each([
    ['the default folder, for an agent', {}, { agentName: 'Learner' }],
    ['the default folder, for a user of an agent', {}, { agentName: 'Learner', userId: 'ann' }],
    ['a folder of its own', { storeDir: true }, { agentName: 'Learner' }],
    ['the place of all agents in a folder', { storeDir: true, common: true }, { agentName: 'Learner' }],
  ])('has what an earlier version saved to a file in %s, and goes on in SQLite', (_place, where: { storeDir?: boolean; common?: boolean }, owner) => {
    failure = unbuilt;
    const home = process.env.PRAISONAI_HOME;
    process.env.PRAISONAI_HOME = dir;
    try {
      const storeDir = where.storeDir ? path.join(dir, 'notes') : undefined;
      new PersonaStore({ ...(where.common ? {} : owner), storeDir }).add('Prefers metric units');
      const open = (who: object = owner) => new PersonaStore({ ...who, storeDir, backend: new SQLiteLearnBackend(path.join(dir, 'learn.db')) });
      const known = (store: PersonaStore) => store.listAll().map(({ content }) => content);
      expect(known(open())).toEqual(['Prefers metric units']);
      if (!where.common) expect(known(open({ agentName: 'Other' }))).toEqual([]);
      open().add('Lives in Oslo');
      expect(known(open()).sort()).toEqual(['Lives in Oslo', 'Prefers metric units']);
      // From here on only SQLite counts, also when nothing is left in it.
      open().clear();
      expect(known(open())).toEqual([]);
    } finally {
      if (home === undefined) delete process.env.PRAISONAI_HOME; else process.env.PRAISONAI_HOME = home;
    }
  });

  onNodeWithSqlite.each([
    ['for an agent', { agentName: 'Learner' }],
    ['for all agents', { scope: 'shared' }],
  ])('has both what was in SQLite before the driver broke, and what went to a file since, %s', async (_whose, owner) => {
    failure = unbuilt;
    const storeDir = path.join(dir, 'notes');
    const backend = new SQLiteLearnBackend(path.join(dir, 'learn.db'));
    new PersonaStore({ backend }).add('Prefers metric units');
    await new Promise((resolve) => setTimeout(resolve, 5)); // an entry's id has the time in it
    const inFile = new PersonaStore({ ...owner, storeDir });
    inFile.add('Lives in Oslo');
    const later = Date.now() / 1000 + 60;
    fs.utimesSync(inFile.storePath, later, later);
    const open = () => new PersonaStore({ ...owner, storeDir, backend });
    const known = () => open().listAll().map(({ content }) => content).sort();
    expect(known()).toEqual(['Lives in Oslo', 'Prefers metric units']);
    fs.utimesSync(inFile.storePath, 1, 1);
    open().add('Is called Ann');
    expect(known()).toEqual(['Is called Ann', 'Lives in Oslo', 'Prefers metric units']);
  });

  onNodeWithSqlite("takes over an agent's own file, also when something newer was saved for all agents", () => {
    failure = unbuilt;
    const storeDir = path.join(dir, 'notes');
    const own = new PersonaStore({ agentName: 'Learner', storeDir });
    own.add('Prefers metric units');
    fs.utimesSync(own.storePath, 1, 1);
    const backend = new SQLiteLearnBackend(path.join(dir, 'learn.db'));
    new PersonaStore({ storeDir, backend, scope: 'shared' }).add('Lives in Oslo');
    const open = () => new PersonaStore({ agentName: 'Learner', storeDir, backend });
    const known = () => open().listAll().map(({ content }) => content);
    expect(known()).toContain('Prefers metric units');
    // Without any SQLite, a file is written also after the agent has a row of its own.
    open().add('Is called Ann');
    const since = new PersonaStore({ agentName: 'Learner', storeDir });
    since.add('Has a cat');
    fs.utimesSync(own.storePath, 1, 1);
    expect(known()).not.toContain('Has a cat');
    const later = Date.now() / 1000 + 60;
    fs.utimesSync(own.storePath, later, later);
    expect(known()).toEqual(expect.arrayContaining(['Has a cat', 'Is called Ann']));
  });

  onNodeWithSqlite('does not bring back for a new agent what was cleared for all after the move', () => {
    failure = unbuilt;
    const storeDir = path.join(dir, 'notes');
    new PersonaStore({ storeDir }).add('Prefers metric units');
    const backend = new SQLiteLearnBackend(path.join(dir, 'learn.db'));
    const all = new PersonaStore({ storeDir, backend, scope: 'shared' });
    expect(all.listAll()).toHaveLength(1);
    all.clear();
    expect(new PersonaStore({ agentName: 'New', storeDir, backend }).listAll()).toEqual([]);
  });

  onNodeWithSqlite('an agent with a place of its own in SQLite gets nothing from a newer file of all agents', () => {
    failure = unbuilt;
    const storeDir = path.join(dir, 'notes');
    const open = () => new PersonaStore({ agentName: 'Learner', storeDir, backend: new SQLiteLearnBackend(path.join(dir, 'learn.db')) });
    open().add('Prefers metric units');
    const all = new PersonaStore({ storeDir, scope: 'shared' });
    all.add('Lives in Oslo');
    const later = Date.now() / 1000 + 60;
    fs.utimesSync(all.storePath, later, later);
    expect(open().listAll().map(({ content }) => content)).toEqual(['Prefers metric units']);
  });

  it('reports what is wrong with the file, and does not try another driver', () => {
    failure = Object.assign(new Error('unable to open database file'), { code: 'SQLITE_CANTOPEN' });
    const file = path.join(dir, 'learn.db');
    expect(() => new SQLiteLearnBackend(file)).toThrow('unable to open database file');
    expect(fs.existsSync(file)).toBe(false);
  });
});

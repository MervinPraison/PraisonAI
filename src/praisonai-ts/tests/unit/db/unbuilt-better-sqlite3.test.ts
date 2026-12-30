/**
 * better-sqlite3 is there, but its native part is not (`npm install --ignore-scripts`),
 * or it was built for another version of Node. Only opening a file shows that.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { SQLiteLearnBackend } from '../../../src/memory/learn/stores';
import { removeFolder } from '../../helpers/remove-folder';

let failure: Error;
jest.mock('better-sqlite3', () => function Database() { throw failure; });

const [major, minor] = process.versions.node.split('.').map(Number);
const onNodeWithSqlite = major > 22 || (major === 22 && minor >= 13) ? it.each : it.skip.each;

describe('the learn store with a better-sqlite3 that cannot open a file', () => {
  let dir: string;
  beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-sqlite-')); });
  afterEach(() => removeFolder(dir));

  const unbuilt = new Error('Could not locate the bindings file. Tried: ...');
  const otherNode = Object.assign(new Error('was compiled against a different Node.js version'), { code: 'ERR_DLOPEN_FAILED' });

  onNodeWithSqlite([['not built', unbuilt], ['built for another Node', otherNode]])('%s: saves to the file with Node\'s own SQLite', (_why, error) => {
    failure = error;
    const file = path.join(dir, 'new', 'learn.db');
    const first = new SQLiteLearnBackend(file);
    first.save('persona', { likes: 'tea' });
    first.close();
    const again = new SQLiteLearnBackend(file);
    expect(again.load('persona')).toEqual({ likes: 'tea' });
    again.close();
  });

  it('reports what is wrong with the file, and does not try another driver', () => {
    failure = Object.assign(new Error('unable to open database file'), { code: 'SQLITE_CANTOPEN' });
    const file = path.join(dir, 'learn.db');
    expect(() => new SQLiteLearnBackend(file)).toThrow('unable to open database file');
    expect(fs.existsSync(file)).toBe(false);
  });
});

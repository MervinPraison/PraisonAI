import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { IgnoreMatcher } from '../../../src/knowledge/indexing';
import { walk } from '../../../src/tools/local/walk';

describe('IgnoreMatcher matches what git matches', () => {
  // The same table as in test_ignore_like_git.py of the Python package, where git checks it.
  it.each([
    ['src/build', 'src/build/x.txt', true],
    ['src/build', 'a/src/build/x.txt', false],
    ['src/build/', 'a/src/build/x.txt', false],
    ['src/build/', 'src/build/x.txt', true],
    ['/build', 'build/x.txt', true],
    ['/build', 'src/build/x.txt', false],
    ['build/', 'src/build/x.txt', true],
    ['build/', 'build', false],
    ['build', 'src/build', true],
    ['doc/*.txt', 'doc/a.txt', true],
    ['doc/*.txt', 'doc/sub/b.txt', false],
    ['doc/?.txt', 'doc/a.txt', true],
    ['a?b', 'a/b', false],
    ['*/temp', 'x/temp/a.txt', true],
    ['*/temp', 'x/y/temp/a.txt', false],
    ['**/logs', 'x/logs/b.txt', true],
    ['doc/**/b.txt', 'doc/x/y/b.txt', true],
    ['*.log', 'x/y/a.log', true],
    ['foo\\ bar.txt', 'foo bar.txt', true],
    ['\\#x.txt', '#x.txt', true],
    ['\\!x.txt', '!x.txt', true],
    ['a\\*.txt', 'a*.txt', true],
    ['a\\*.txt', 'ab.txt', false],
    ['**/a\\[1].txt', 'x/a[1].txt', true],
    ['notes.txt  ', 'notes.txt', true],
    ['name\\ ', 'name ', true],
    ['name\\ ', 'name', false],
    ['name\\\\ ', 'name', false],
    ['name\\', 'name', false],
    ['/', 'a/b.txt', false],
    ['!', 'a/b.txt', false],
  ])('%s and %s', (rule, file, ignored) => {
    expect(new IgnoreMatcher([rule]).shouldIgnore(file)).toBe(ignored);
    expect(new IgnoreMatcher([rule]).shouldIgnore(`./${file}`)).toBe(ignored);
    expect(new IgnoreMatcher([rule]).shouldIgnore(file.replace(/\//g, '\\'))).toBe(ignored);
  });

  // The same lists as in test_ignore_like_git.py of the Python package.
  it.each([
    [['src/build', '!src/build/keep.txt'], 'src/build/keep.txt', true],
    [['*', '!keep.txt'], 'sub/keep.txt', true],
    [['*.env', '!config/'], 'config/x.env', true],
    [['*', '!sub/', '!keep.txt'], 'sub/keep.txt', false],
    [['*', '!keep.txt'], './keep.txt', false],
    [['*.env', '!config/'], 'config/', false],
    [['build/'], 'build/', true],
    [['.env', '!apps/web'], 'apps/web/.env', true],
    [['apps/web', '!apps/web'], 'apps/web/a.txt', false],
    [['!a.log', '*.log'], 'a.log', true],
    [['*.log', '!a.log'], 'a.log', false],
    [['*', '!*/', '!*.txt'], 'src/secret.key', true],
    [['*', '!*/', '!*.txt'], 'src/a.txt', false],
    [['*', '!src/**/', '!*.txt'], 'src/lib/secret.key', true],
  ])('%j in that order and %s', (rules, file, ignored) => {
    expect(new IgnoreMatcher(rules).shouldIgnore(file)).toBe(ignored);
  });

  it('is used by the file tools, which do not enter an ignored folder', async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ignore-'));
    try {
      for (const name of ['lib/a.txt', 'src/lib/b.txt', 'src/gen/c.txt', 'docs/d.txt', 'docs/sub/e.txt', 'x/tmp/f.txt', 'tmp/g.txt']) {
        fs.mkdirSync(path.dirname(path.join(root, name)), { recursive: true });
        fs.writeFileSync(path.join(root, name), 'text');
      }
      fs.writeFileSync(path.join(root, '.gitignore'), '/lib\nsrc/gen\ndocs/*.txt\ntmp/\n');
      const read = jest.spyOn(fs.promises, 'readdir');
      const found: string[] = [];
      for await (const file of walk(root)) found.push(file.relative);
      const folders = read.mock.calls.map(([folder]) => path.relative(root, String(folder)).split(path.sep).join('/'));
      read.mockRestore();

      expect(found.sort()).toEqual(['.gitignore', 'docs/sub/e.txt', 'src/lib/b.txt']);
      expect(folders.sort()).toEqual(['', 'docs', 'docs/sub', 'src', 'src/lib', 'x']);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });
});

import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { LearnManager, PersonaStore, SQLiteLearnBackend } from '../../../../src/memory/learn';
import { Logger } from '../../../../src/utils/logger';
import { removeFolder } from '../../../helpers/remove-folder';

let home: string;
const saved = process.env.PRAISONAI_HOME;
beforeEach(() => { home = process.env.PRAISONAI_HOME = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-owners-')); });
afterEach(() => {
  jest.restoreAllMocks();
  if (saved === undefined) delete process.env.PRAISONAI_HOME; else process.env.PRAISONAI_HOME = saved;
  removeFolder(home);
});

type Owner = [userId?: string | null, agentName?: string | null];
const PLACES: Array<[string, () => object]> = [
  ['the default folder', () => ({})],
  ['a storePath', () => ({ storePath: path.join(home, 'notes') })],
  ['a SQLite file', () => ({ backend: 'sqlite', dbUrl: path.join(home, 'learn.db') })],
];
const open = (place: object, [userId, agentName]: Owner) =>
  new LearnManager({ insights: false, thread: false, ...place }, userId, null, null, agentName);
/** A file or a key as an earlier release wrote it. */
const entry = (content: string) => ({ persona_0_1: { id: 'persona_0_1', content, metadata: {}, created_at: '2026-01-01', updated_at: '2026-01-01', use_count: 0, last_used: null } });
const write = (file: string, content: string) => {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(entry(content)));
};
/** The same in `place`: right in its storePath, or under the name of the store in its database. */
const writeCommon = (place: { storePath?: string; dbUrl?: string }, content: string) => {
  if (!place.dbUrl) return write(path.join(place.storePath!, 'persona.json'), content);
  const backend = new SQLiteLearnBackend(place.dbUrl, 'learn_store');
  backend.save('persona', entry(content));
  backend.close();
};

/** Ids that some file system, or a replacement of characters, would make one. */
const digestOf = (id: string) => path.basename(path.dirname(new PersonaStore({ userId: id }).storePath));
const LIKE = ['ann', 'Ann', 'ANN', 'ann ', 'ann.', ' ann', 'ann/', 'ann//x', 'ann/x', 'ann\\x', 'ann:x', 'ann_x', 'ann?x', 'ann%2Fx', '', ' ', '  ', 'default',
  '~', 'con', 'CON', 'con.txt', 'nul', 'com1', 'persona', 'persona.json', 'private', '\u00e9', 'e\u0301', '\u0131', 'i', 'I', '\u212a', 'k', '\ud800', '\ud801', '\ufffd',
  'x'.repeat(300), 'x'.repeat(301), `${'x'.repeat(300)}y`, '42', '042'];

describe.each(PLACES)('owners in %s', (_name, place) => {
  it.each([['a user', (id: string): Owner => [id]], ['a user of an agent', (id: string): Owner => [id, 'Helper']], ['an agent of a user', (id: string): Owner => ['ann', id]]])(
    'each id has its own place (%s)', (_kind, owner) => {
      const ids = [...LIKE, digestOf('Ann'), `ann/${digestOf('Helper')}`];
      const all = ids.map(owner);
      all.forEach((one, index) => { open(place(), one).capturePersona(`of ${index}`); });
      all.forEach((one, index) => expect([ids[index], open(place(), one).getPersonaContext()]).toEqual([ids[index], [`of ${index}`]]));
    });

  it('a user of an agent and a user whose id looks like both are two', () => {
    open(place(), ['ann', 'helper']).capturePersona('of ann');
    for (const id of ['ann', 'ann/helper', 'helper']) expect(open(place(), [id]).getPersonaContext()).toEqual([]);
    expect(open(place(), [null, 'helper']).getPersonaContext()).toEqual([]);
  });

  it('a scope that is not known does not share', () => {
    open({ ...place(), scope: 'Shared' }, ['ann', 'Helper']).capturePersona('of ann');
    expect(open({ ...place(), scope: 'Shared' }, ['bob', 'Helper']).getPersonaContext()).toEqual([]);
  });
});

describe.each(PLACES.slice(1))('a place for several owners: %s', (_name, place) => {
  const texts = (more: object, owner: Owner) => open({ ...place(), ...more }, owner).getPersonaContext().sort();

  it.each(['helper', 'Helper', 'default'])('an agent and a user of one name are two: %s', (id) => {
    open(place(), [null, id]).capturePersona('of the agent');
    open(place(), [id]).capturePersona('of the user');
    expect(texts({}, [null, id])).toEqual(['of the agent']);
    expect(texts({}, [id])).toEqual(['of the user']);
  });

  it.each(['shared', 'global'])('scope: %s uses what is there, for each agent and user', (scope) => {
    writeCommon(place(), 'old');
    open({ ...place(), scope }, ['ann', 'Helper']).capturePersona('new');
    for (const owner of [['bob', 'Other'], [null, 'Helper'], []] as Owner[]) expect(texts({ scope }, owner)).toEqual(['new', 'old']);
  });

  it('what an agent has cleared stays cleared, for that agent only', () => {
    writeCommon(place(), 'old');
    const helper = open(place(), [null, 'Helper']);
    expect(helper.getPersonaContext()).toEqual(['old']);
    helper.clearAll();
    expect(texts({}, [null, 'Helper'])).toEqual([]);
    expect(texts({}, [null, 'Other'])).toEqual(['old']);
  });

  it('a user is told once for each place what is not used, and which setting uses it', () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    const other = Object.fromEntries(Object.entries(place()).map(([key, value]) => [key, key === 'backend' ? value : `${value}2`]));
    for (const one of [place(), other]) {
      writeCommon(one, 'old');
      for (const owner of [['ann', 'Helper'], ['bob']] as Owner[]) expect(open(one, owner).getPersonaContext()).toEqual([]);
      expect(warn).toHaveBeenLastCalledWith(expect.stringMatching(/saved without a user.*scope: 'shared'/));
    }
    expect(warn).toHaveBeenCalledTimes(2);
  });
});

describe('names of folders', () => {
  it.each(['..', '.', '../x', 'a/../b', 'a\0b'])('any id has a folder below a storePath: %j', (id) => {
    const storePath = path.join(home, 'notes');
    open({ storePath }, [id]).capturePersona('of the id');
    expect(open({ storePath }, [id]).getPersonaContext()).toEqual(['of the id']);
    expect(fs.readdirSync(home)).toEqual(['notes']);
    expect(fs.readdirSync(storePath)).toEqual(['private']);
  });

  it('in a storePath are made by the first save, so that one with learnings may be read-only', () => {
    const storePath = path.join(home, 'notes');
    writeCommon({ storePath }, 'old');
    const mkdir = jest.spyOn(jest.requireActual<typeof fs>('fs'), 'mkdirSync');
    const helper = open({ storePath }, [null, 'Helper']);
    expect(mkdir.mock.calls.filter(([folder]) => folder !== storePath)).toEqual([]);
    expect(helper.getPersonaContext()).toEqual(['old']);
  });

  it('are not listed to open the one of a user', () => {
    open({}, ['ann']).capturePersona('of ann');
    const list = jest.spyOn(jest.requireActual<typeof fs>('fs'), 'readdirSync');
    expect(open({}, ['ann']).getPersonaContext()).toEqual(['of ann']);
    expect(list).not.toHaveBeenCalled();
  });

  it('stay the same when another program makes one under the id itself', () => {
    open({}, [null, 'Helper']).capturePersona('new');
    fs.mkdirSync(path.join(home, 'learn', 'private', 'Helper'));
    expect(open({}, [null, 'Helper']).getPersonaContext()).toEqual(['new']);
  });

  it('differ also where letter case does not count, and none is reserved', () => {
    const folders = LIKE.filter((id) => id !== 'ann/x').map((id) => path.relative(home, new PersonaStore({ userId: id }).storePath));
    expect(new Set(folders.map((name) => name.toLowerCase().normalize('NFC'))).size).toBe(folders.length);
    for (const folder of folders) {
      expect(folder).toMatch(/^learn.private.[a-z0-9_~-]{1,100}.persona\.json$/);
      expect(folder).not.toMatch(/private.(con|nul|com1)[/\\]/);
    }
  });

  it('a user keeps off a folder that the file system finds under another spelling', () => {
    write(path.join(home, 'learn', 'private', 'Ann', 'persona.json'), 'of Ann');
    // As on macOS and Windows: the folder Ann is found as ann too.
    const realFs = jest.requireActual('fs');
    const exists = realFs.existsSync;
    const real = (file: string) => String(file).replace(/([/\\]private[/\\])ann(?=[/\\]|$)/i, '$1Ann');
    const read = realFs.readFileSync;
    jest.spyOn(realFs, 'existsSync').mockImplementation((file: any) => exists(real(file)));
    jest.spyOn(realFs, 'readFileSync').mockImplementation((file: any, ...more: any[]) => read(typeof file === 'string' ? real(file) : file, ...more));
    const realpath = realFs.realpathSync.native;
    jest.spyOn(realFs.realpathSync, 'native').mockImplementation((file: any) => realpath(real(file)));
    expect(open({}, ['Ann']).getPersonaContext()).toEqual(['of Ann']);
    expect(open({}, ['ann']).getPersonaContext()).toEqual([]);
    expect(open({}, ['ANN']).getPersonaContext()).toEqual([]);
  });
});

describe('what an earlier release saved', () => {
  it.each(['ann', 'Ann', 'Ann Lee', 'team/Ann', 'ann@example.com', 'x'.repeat(200)])('is found and kept where it is: %s', (id) => {
    const file = path.join(home, 'learn', 'private', id, 'persona.json');
    write(file, 'old');
    for (const owner of [[id], [null, id]] as Owner[]) expect(open({}, owner).getPersonaContext()).toEqual(['old']);
    open({}, [id, 'Helper']).capturePersona('of an agent'); // makes a place of its own, and this one stays in use
    open({}, [id]).capturePersona('new');
    expect(fs.readFileSync(file, 'utf8')).toContain('"new"');
  });

  it.each(PLACES.slice(1))('in %s: a named agent says that it gets its own place, once', (_name, place) => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    writeCommon(place() as { storePath?: string; dbUrl?: string }, 'old');
    const name = `Helper of ${_name}`;
    for (let turn = 0; turn < 2; turn += 1) open(place(), [null, name]);
    expect(warn.mock.calls).toEqual([[expect.stringMatching(new RegExp(`^Agent ${name} gets its own place.*scope: 'shared'`))]]);
    open({ ...place(), scope: 'shared' }, [null, 'Other']);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('in a storePath is read for an agent without a user, until it has saved its own', () => {
    const storePath = path.join(home, 'notes');
    const old = path.join(storePath, 'persona.json');
    write(old, 'old');
    open({ storePath }, [null, 'Helper']).capturePersona('new');
    expect(open({ storePath }, [null, 'Helper']).getPersonaContext().sort()).toEqual(['new', 'old']);
    expect(open({ storePath }, [null, 'Other']).getPersonaContext()).toEqual(['old']);
    expect(JSON.parse(fs.readFileSync(old, 'utf8'))).toEqual(entry('old'));
  });

  it('in a SQLite file is read for an agent without a user, until it has saved its own', () => {
    const dbUrl = path.join(home, 'learn.db');
    const backend = new SQLiteLearnBackend(dbUrl, 'learn_store');
    backend.save('persona', entry('old'));
    const place = { backend: 'sqlite', dbUrl };
    open(place, [null, 'Helper']).capturePersona('new');
    expect(open(place, [null, 'Helper']).getPersonaContext().sort()).toEqual(['new', 'old']);
    expect(open(place, [null, 'Other']).getPersonaContext()).toEqual(['old']);
    expect(open(place, ['ann', 'Helper']).getPersonaContext()).toEqual([]);
    expect(backend.load('persona')).toEqual(entry('old'));
    // A row of its own that cannot be read is not the same as none.
    backend.save(backend.listKeys().find((key) => key !== 'persona')!, null as never);
    expect(open(place, [null, 'Helper']).getPersonaContext()).toEqual([]);
    backend.close();
  });

  it('is not read when it is damaged, and stays as it is, with a warning', () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    const storePath = path.join(home, 'notes');
    write(path.join(storePath, 'persona.json'), 'old');
    fs.writeFileSync(path.join(storePath, 'persona.json'), '{"a":');
    open({ storePath }, [null, 'Helper']).capturePersona('new');
    expect(open({ storePath }, [null, 'Helper']).getPersonaContext()).toEqual(['new']);
    expect(fs.readdirSync(storePath).sort()).toEqual(['persona.json', 'private']);
    expect(warn.mock.calls).toEqual([[expect.stringMatching(/persona\.json is damaged/)]]);
  });

  it('in the folder of an agent is not read for a user, who is told once where it is', () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    const file = path.join(home, 'learn', 'private', 'Helper', 'persona.json');
    write(file, 'old');
    for (const id of ['ann', 'bob']) expect(open({}, [id, 'Helper']).getPersonaContext()).toEqual([]);
    expect(warn.mock.calls).toEqual([[expect.stringMatching(/saved without a user, so it is not used for one\.$/)]]);
    expect(warn.mock.calls[0][0]).toContain(file);
  });

  it('under a storePath of its own keeps its key in a database', () => {
    const backend = new SQLiteLearnBackend(path.join(home, 'learn.db'), 'learn_store');
    new PersonaStore({ storePath: path.join(home, 'mine.json'), userId: 'ann', backend }).add('x');
    expect(backend.listKeys()).toEqual(['mine']);
    backend.close();
  });
});

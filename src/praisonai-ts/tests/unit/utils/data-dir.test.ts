import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const realOs = jest.requireActual<typeof import('os')>('os');
let mockHome: string | undefined;

jest.mock('os', () => ({
  ...jest.requireActual<typeof import('os')>('os'),
  homedir: () => mockHome ?? jest.requireActual<typeof import('os')>('os').homedir(),
}));

import { getDataDir } from '../../../src/utils/data-dir';
import { findDataDir } from '../../../src/utils/find-data-dir';

describe('getDataDir / findDataDir (Python paths.py parity)', () => {
  const ENV_KEYS = ['PRAISONAI_HOME', 'XDG_DATA_HOME'] as const;
  const savedEnv: Partial<Record<(typeof ENV_KEYS)[number], string | undefined>> = {};
  let tmp: string;
  let fakeHome: string;

  beforeEach(() => {
    for (const key of ENV_KEYS) {
      savedEnv[key] = process.env[key];
      delete process.env[key];
    }
    tmp = fs.realpathSync(fs.mkdtempSync(path.join(realOs.tmpdir(), 'praison-data-dir-')));
    fakeHome = path.join(tmp, 'home');
    fs.mkdirSync(fakeHome, { recursive: true });
    mockHome = fakeHome;
  });

  afterEach(() => {
    mockHome = undefined;
    for (const key of ENV_KEYS) {
      if (savedEnv[key] === undefined) delete process.env[key];
      else process.env[key] = savedEnv[key];
    }
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it('uses PRAISONAI_HOME when set to an absolute path, even if ~/.praisonai exists', () => {
    fs.mkdirSync(path.join(fakeHome, '.praisonai'));
    const custom = path.join(tmp, 'custom-home');
    process.env.PRAISONAI_HOME = custom;
    expect(getDataDir()).toBe(custom);
  });

  it('resolves a relative PRAISONAI_HOME against the current directory', () => {
    process.env.PRAISONAI_HOME = 'relative/x';
    expect(getDataDir()).toBe(path.resolve('relative/x'));
  });

  it('expands a leading ~ in PRAISONAI_HOME like Python Path.expanduser()', () => {
    process.env.PRAISONAI_HOME = '~/custom-praisonai';
    expect(getDataDir()).toBe(path.join(fakeHome, 'custom-praisonai'));

    process.env.PRAISONAI_HOME = '~';
    expect(getDataDir()).toBe(fakeHome);

    process.env.PRAISONAI_HOME = '~\\win-praisonai';
    expect(getDataDir()).toBe(path.join(fakeHome, 'win-praisonai'));
  });

  it('does not treat ~other as the current user home', () => {
    process.env.PRAISONAI_HOME = '~other/praisonai';
    expect(getDataDir()).toBe(path.resolve('~other/praisonai'));
  });

  it('prefers existing ~/.praisonai over ~/.praison and XDG_DATA_HOME', () => {
    const modern = path.join(fakeHome, '.praisonai');
    const legacy = path.join(fakeHome, '.praison');
    fs.mkdirSync(modern);
    fs.mkdirSync(legacy);
    process.env.XDG_DATA_HOME = path.join(tmp, 'xdg');

    expect(getDataDir()).toBe(modern);
  });

  it('prefers existing legacy ~/.praison over XDG_DATA_HOME', () => {
    const legacy = path.join(fakeHome, '.praison');
    fs.mkdirSync(legacy);
    process.env.XDG_DATA_HOME = path.join(tmp, 'xdg');

    expect(getDataDir()).toBe(legacy);
  });

  it('honours absolute XDG_DATA_HOME when neither ~/.praisonai nor ~/.praison exists', () => {
    const xdg = path.join(tmp, 'xdg-data');
    process.env.XDG_DATA_HOME = xdg;

    expect(getDataDir()).toBe(path.join(xdg, 'praisonai'));
  });

  it('ignores relative XDG_DATA_HOME and falls back to ~/.praisonai', () => {
    for (const rel of ['relative/xdg', './xdg', '~/xdg']) {
      process.env.XDG_DATA_HOME = rel;
      expect(getDataDir()).toBe(path.join(fakeHome, '.praisonai'));
    }
  });

  it('falls back to ~/.praisonai when nothing is set or exists', () => {
    expect(getDataDir()).toBe(path.join(fakeHome, '.praisonai'));
    expect(findDataDir(fs, os, path)).toBe(path.join(fakeHome, '.praisonai'));
  });
});

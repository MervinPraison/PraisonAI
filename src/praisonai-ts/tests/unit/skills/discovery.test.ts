import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

let mockHome: string | undefined;
let mockHomeError: Error | undefined;
jest.mock('os', () => ({
  ...jest.requireActual<typeof import('os')>('os'),
  homedir: () => {
    if (mockHomeError) throw mockHomeError;
    return mockHome ?? jest.requireActual<typeof import('os')>('os').homedir();
  },
}));

import { discoverSkills, discoverSkill, loadSkill, getDefaultSkillDirs, SkillManager } from '../../../src/skills';
import { getDataDir } from '../../../src/utils/data-dir';

describe('discoverSkills / loadSkill (discovery.py:77, __init__.py:166 parity)', () => {
  let tmp: string;
  let warnSpy: jest.SpyInstance;

  const writeSkill = (base: string, dirName: string, name = dirName, extra = '') => {
    const dir = path.join(base, dirName);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(
      path.join(dir, 'SKILL.md'),
      `---\nname: ${name}\ndescription: Skill ${name}\n${extra}---\n# ${name}\n\nInstructions for ${name}.\n`
    );
    return dir;
  };

  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'skills-discover-'));
    warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => {
    warnSpy.mockRestore();
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  it('finds a skill in a temp dir and ignores a non-skill dir', async () => {
    writeSkill(tmp, 'alpha');
    fs.mkdirSync(path.join(tmp, 'not-a-skill'));
    fs.writeFileSync(path.join(tmp, 'not-a-skill', 'README.md'), 'nothing here');
    fs.writeFileSync(path.join(tmp, 'loose-file.txt'), 'ignored');

    const found = await discoverSkills([tmp], false);

    expect(found.map((s) => s.name)).toEqual(['alpha']);
    expect(found[0].description).toBe('Skill alpha');
    expect(found[0].path).toBe(path.join(tmp, 'alpha'));
    expect(warnSpy).not.toHaveBeenCalled();
  });

  it('skips invalid skills with a warning and keeps the valid ones', async () => {
    writeSkill(tmp, 'good');
    const bad = path.join(tmp, 'bad');
    fs.mkdirSync(bad);
    fs.writeFileSync(path.join(bad, 'SKILL.md'), '---\ndescription: no name\n---\nBody');

    const found = await discoverSkills([tmp], false);
    expect(found.map((s) => s.name)).toEqual(['good']);
    expect(warnSpy).toHaveBeenCalledTimes(1);
    expect(warnSpy.mock.calls[0][0]).toMatch(/Skipping invalid skill/);
  });

  it('earlier directories win on name collisions and dirs are de-duplicated', async () => {
    const first = path.join(tmp, 'first');
    const second = path.join(tmp, 'second');
    writeSkill(first, 'dup');
    const dir2 = writeSkill(second, 'dup');
    fs.writeFileSync(path.join(dir2, 'SKILL.md'), '---\nname: dup\ndescription: from second\n---\nB');

    const found = await discoverSkills([first, second, first], false);
    expect(found).toHaveLength(1);
    expect(found[0].description).toBe('Skill dup');
  });

  it('treats a directory that is itself a skill as a single skill', async () => {
    const dir = writeSkill(tmp, 'solo');
    const found = await discoverSkills([dir], false);
    expect(found.map((s) => s.name)).toEqual(['solo']);
  });

  it('ignores non-existent explicit dirs and, with includeDefaults=false, returns []', async () => {
    expect(await discoverSkills([path.join(tmp, 'missing')], false)).toEqual([]);
    expect(await discoverSkills(undefined, false)).toEqual([]);
  });

  it('accepts fetch()-protocol remote sources after local dirs and never throws', async () => {
    writeSkill(tmp, 'local');
    const remote = path.join(tmp, 'remote-root');
    writeSkill(remote, 'remote-skill');
    const source = { fetch: jest.fn(async () => [remote]) };
    const failing = { fetch: () => { throw new Error('boom'); } };

    const found = await discoverSkills([path.join(tmp, 'local')], false, [source, failing, 'https://example.com/x.git']);
    expect(found.map((s) => s.name)).toEqual(['local', 'remote-skill']);
    expect(source.fetch).toHaveBeenCalledTimes(1);
  });

  it('getDefaultSkillDirs returns only existing directories', () => {
    for (const d of getDefaultSkillDirs()) {
      expect(fs.statSync(d).isDirectory()).toBe(true);
    }
  });

  it('discoverSkill returns props for a valid dir and undefined otherwise', async () => {
    const dir = writeSkill(tmp, 'single');
    expect((await discoverSkill(dir))?.name).toBe('single');
    expect(await discoverSkill(path.join(tmp, 'nope'))).toBeUndefined();
    fs.mkdirSync(path.join(tmp, 'empty'));
    expect(await discoverSkill(path.join(tmp, 'empty'))).toBeUndefined();
  });

  describe('loadSkill', () => {
    it('loads by path (directory or SKILL.md) with instructions', async () => {
      const dir = writeSkill(tmp, 'by-path');
      const skill = await loadSkill(dir);
      expect(skill?.metadata.name).toBe('by-path');
      expect(skill?.instructions).toContain('Instructions for by-path.');
      expect(skill?.path).toBe(dir);

      const viaFile = await loadSkill(path.join(dir, 'SKILL.md'));
      expect(viaFile?.metadata.name).toBe('by-path');
    });

    it('loads by name from the given skillDirs', async () => {
      writeSkill(tmp, 'named');
      const skill = await loadSkill('named', [tmp]);
      expect(skill?.metadata.name).toBe('named');
      expect(skill?.instructions).toContain('Instructions for named.');
    });

    it('errors on a missing path', async () => {
      await expect(loadSkill(path.join(tmp, 'does-not-exist'))).rejects.toThrow(/does not exist/);
      const noMd = path.join(tmp, 'no-md');
      fs.mkdirSync(noMd);
      await expect(loadSkill(noMd)).rejects.toThrow(/SKILL\.md not found/);
    });

    it('returns undefined for an unknown name (Python returns None)', async () => {
      writeSkill(tmp, 'other');
      expect(await loadSkill('unknown-skill', [tmp])).toBeUndefined();
    });
  });

  describe('shared data directory resolution (DUP-JS-03)', () => {
    const ENV_KEYS = ['PRAISONAI_HOME', 'XDG_DATA_HOME', 'HOME', 'USERPROFILE'] as const;
    const savedEnv: Partial<Record<(typeof ENV_KEYS)[number], string | undefined>> = {};
    let fakeHome: string;
    let isolatedCwd: string;
    let prevCwd: string;

    beforeEach(() => {
      prevCwd = process.cwd();
      for (const key of ENV_KEYS) {
        savedEnv[key] = process.env[key];
        delete process.env[key];
      }
      const realTmp = fs.realpathSync(tmp);
      fakeHome = path.join(realTmp, 'fake-home');
      isolatedCwd = path.join(realTmp, 'work');
      fs.mkdirSync(fakeHome, { recursive: true });
      fs.mkdirSync(isolatedCwd, { recursive: true });
      process.chdir(isolatedCwd);
      mockHome = fakeHome;
    });

    afterEach(() => {
      mockHome = undefined;
      mockHomeError = undefined;
      process.chdir(prevCwd);
      for (const key of ENV_KEYS) {
        if (savedEnv[key] === undefined) delete process.env[key];
        else process.env[key] = savedEnv[key];
      }
    });

    it('honours absolute XDG_DATA_HOME when no ~/.praisonai or ~/.praison exists', async () => {
      const xdg = path.join(tmp, 'xdg-data');
      const xdgSkills = path.join(xdg, 'praisonai', 'skills');
      const xdgRemoteCurrent = path.join(xdg, 'praisonai', 'cache', 'remote-skills', 'demo', 'current');
      writeSkill(xdgSkills, 'xdg-skill');
      writeSkill(xdgRemoteCurrent, 'xdg-remote-skill');
      process.env.XDG_DATA_HOME = xdg;

      expect(getDataDir()).toBe(path.join(xdg, 'praisonai'));
      expect(getDefaultSkillDirs()).toContain(xdgSkills);
      expect(getDefaultSkillDirs()).toContain(xdgRemoteCurrent);

      const discovered = await discoverSkills(undefined, true);
      expect(discovered.map((s) => s.name)).toContain('xdg-skill');
      expect(discovered.map((s) => s.name)).toContain('xdg-remote-skill');

      // SkillManager discovers from the same XDG data dir even without HOME/USERPROFILE.
      const manager = new SkillManager({ includeProject: false });
      const managed = await manager.discover();
      expect(managed.map((s) => s.metadata.name)).toContain('xdg-skill');
    });

    it('ignores relative XDG_DATA_HOME and falls back to ~/.praisonai/skills', () => {
      const relXdg = 'rel-xdg';
      const relSkills = path.join(isolatedCwd, relXdg, 'praisonai', 'skills');
      writeSkill(relSkills, 'rel-skill');
      process.env.XDG_DATA_HOME = relXdg;

      expect(getDataDir()).toBe(path.join(fakeHome, '.praisonai'));
      expect(getDefaultSkillDirs()).not.toContain(relSkills);
      expect(getDefaultSkillDirs()).not.toContain(path.join(relXdg, 'praisonai', 'skills'));
    });

    it('prefers existing ~/.praisonai or legacy ~/.praison over XDG_DATA_HOME', () => {
      const xdg = path.join(tmp, 'xdg-data');
      const xdgSkills = path.join(xdg, 'praisonai', 'skills');
      writeSkill(xdgSkills, 'xdg-skill');
      process.env.XDG_DATA_HOME = xdg;

      const legacySkills = path.join(fakeHome, '.praison', 'skills');
      writeSkill(legacySkills, 'legacy-skill');
      expect(getDefaultSkillDirs()).toContain(legacySkills);
      expect(getDefaultSkillDirs()).not.toContain(xdgSkills);

      const modernSkills = path.join(fakeHome, '.praisonai', 'skills');
      writeSkill(modernSkills, 'modern-skill');
      expect(getDefaultSkillDirs()).toContain(modernSkills);
      expect(getDefaultSkillDirs()).not.toContain(legacySkills);
      expect(getDefaultSkillDirs()).not.toContain(xdgSkills);
    });

    it('expands leading ~ in PRAISONAI_HOME consistently across getDataDir, discovery, and SkillManager', async () => {
      const customSkills = path.join(fakeHome, 'my-praison', 'skills');
      writeSkill(customSkills, 'tilde-skill');
      // Also create a legacy ~/.praison/skills to verify PRAISONAI_HOME isolation in SkillManager.
      writeSkill(path.join(fakeHome, '.praison', 'skills'), 'leaked-legacy');
      process.env.HOME = fakeHome;
      process.env.PRAISONAI_HOME = '~/my-praison';

      expect(getDataDir()).toBe(path.join(fakeHome, 'my-praison'));
      expect(getDefaultSkillDirs()).toContain(customSkills);

      const discovered = await discoverSkills(undefined, true);
      expect(discovered.map((s) => s.name)).toContain('tilde-skill');

      const manager = new SkillManager({ includeProject: false });
      const managed = await manager.discover();
      expect(managed.map((s) => s.metadata.name)).toEqual(['tilde-skill']);
    });

    it('discovers project and explicit paths when os.homedir() throws and home env vars are unset', async () => {
      mockHome = undefined;
      mockHomeError = Object.assign(new Error('uv_os_homedir returned ENOENT'), { code: 'ERR_SYSTEM_ERROR' });
      const explicitDir = path.join(tmp, 'explicit-skills');
      writeSkill(explicitDir, 'explicit-skill');
      writeSkill(path.join(isolatedCwd, '.praisonai', 'skills'), 'project-skill');

      const manager = new SkillManager({ paths: [explicitDir] });
      const managed = await manager.discover();
      expect(managed.map((s) => s.metadata.name)).toEqual(['explicit-skill', 'project-skill']);
    });
  });
});

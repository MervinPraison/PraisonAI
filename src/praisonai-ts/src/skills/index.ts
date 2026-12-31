/**
 * Skills System - Agent Skills standard implementation
 */

import * as fs from 'fs';
import * as path from 'path';
import { findSkillMd, parseYamlFrontmatter } from './parser';
import { getDataDir } from '../utils/data-dir';

export interface SkillMetadata {
  name: string;
  description: string;
  license?: string;
  compatibility?: string;
  allowedTools?: string[];
  metadata?: Record<string, string>;
  /** When to use the skill, shown to the model after the description. */
  whenToUse?: string;
  /** `true` hides the skill from the model. */
  disableModelInvocation?: boolean;
}

export interface Skill {
  metadata: SkillMetadata;
  instructions: string;
  path?: string;
}

/** What `Agent({ skills })` accepts: folders or names of skills, loaded skills, or where to look for them. */
export type SkillsInput = string | Skill | Array<string | Skill> | SkillDiscoveryOptions | SkillManager;

export interface SkillDiscoveryOptions {
  paths?: string[];
  includeSystem?: boolean;
  includeUser?: boolean;
  includeProject?: boolean;
  /** Folders with skills in them, searched like `paths`. The name in Python's SkillsConfig. */
  dirs?: string[];
  /** Look in the project and the user folders too. Default: true. `includeProject` and `includeUser` go first. */
  autoDiscover?: boolean;
}

/** A list, written as a YAML list or as words with spaces or commas between them. */
function words(value: string | string[] | undefined): string[] | undefined {
  return Array.isArray(value) ? value : value?.split(/[\s,]+/).filter(Boolean);
}

/**
 * Parse SKILL.md file
 */
export function parseSkillFile(content: string): Skill {
  const text = content.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');
  const frontmatterMatch = text.match(/^---[ \t]*\n([\s\S]*?)\n---[ \t]*(?:\n([\s\S]*))?$/);

  if (!frontmatterMatch) {
    throw new Error('Invalid SKILL.md format: missing frontmatter');
  }

  const [, frontmatter, instructions = ''] = frontmatterMatch;
  const metadata = parseYamlFrontmatter(frontmatter);

  if (!metadata.name || !metadata.description) {
    throw new Error('Invalid SKILL.md: name and description are required');
  }

  return {
    metadata: {
      name: metadata.name,
      description: metadata.description,
      license: metadata.license,
      compatibility: metadata.compatibility,
      allowedTools: words(metadata['allowed-tools']),
      metadata: metadata.metadata,
      ...(metadata.when_to_use && { whenToUse: String(metadata.when_to_use) }),
      ...(metadata['disable-model-invocation'] === 'true' && { disableModelInvocation: true }),
    },
    instructions: instructions.trim()
  };
}

/**
 * Skill Manager - Load and manage skills
 */
export class SkillManager {
  private skills: Map<string, Skill> = new Map();
  private discoveryPaths: string[] = [];

  constructor(options: SkillDiscoveryOptions = {}) {
    this.setupDiscoveryPaths(options);
  }

  private setupDiscoveryPaths(options: SkillDiscoveryOptions): void {
    const { includeProject = options.autoDiscover, includeUser = options.autoDiscover } = options;
    this.discoveryPaths.push(...[...(options.paths ?? []), ...(options.dirs ?? [])]
      .map((dir) => dir.replace(/^~(?=[\\/]|$)/, process.env.HOME || process.env.USERPROFILE || '~')));

    if (includeProject !== false) {
      this.discoveryPaths.push('./.praisonai/skills', './.praison/skills', './.claude/skills');
    }

    if (includeUser !== false) {
      let userSkills: string | undefined;
      try {
        userSkills = path.join(getDataDir(), 'skills');
      } catch {
        // ignore when home dir unavailable
      }
      const home = process.env.PRAISONAI_HOME ? '' : (process.env.HOME || process.env.USERPROFILE || '');
      const legacy = home && path.join(home, '.praison/skills');
      if (userSkills) this.discoveryPaths.push(userSkills);
      if (legacy && legacy !== userSkills) this.discoveryPaths.push(legacy);
    }

    if (options.includeSystem) {
      this.discoveryPaths.push('/etc/praison/skills');
    }
  }

  /**
   * Discover and load skills from configured paths. When two have the same
   * name, the one in the earlier path is used: your own `paths` first, then the
   * project, the user and the system. A path may also be the folder of one skill.
   */
  async discover(): Promise<Skill[]> {
    const discovered: Skill[] = [];
    const found = new Set<string>();

    for (const basePath of this.discoveryPaths) {
      if (!fs.existsSync(basePath)) continue;

      const folders = fs.existsSync(path.join(basePath, 'SKILL.md'))
        ? [basePath]
        : fs.readdirSync(basePath, { withFileTypes: true })
          // A linked skill folder counts too.
          .filter((entry) => entry.isDirectory() || entry.isSymbolicLink())
          .map((entry) => path.join(basePath, entry.name));
      for (const folder of folders) {
        const skillPath = path.join(folder, 'SKILL.md');
        if (!fs.existsSync(skillPath)) continue;
        try {
          const skill = await this.loadSkill(skillPath);
          if (found.has(skill.metadata.name)) continue;
          found.add(skill.metadata.name);
          discovered.push(skill);
          this.skills.set(skill.metadata.name, skill);
        } catch (e) {
          // Skip invalid skills
        }
      }
    }

    return discovered;
  }

  /**
   * Load a skill from a SKILL.md file
   */
  async loadSkill(skillPath: string): Promise<Skill> {
    const content = fs.readFileSync(skillPath, 'utf-8');
    return { ...parseSkillFile(content), path: path.dirname(skillPath) };
  }

  /**
   * Register a skill manually
   */
  register(skill: Skill): void {
    this.skills.set(skill.metadata.name, skill);
  }

  /**
   * Get a skill by name
   */
  get(name: string): Skill | undefined {
    return this.skills.get(name);
  }

  /**
   * List all loaded skills, or those with the given names
   */
  list(names?: string[]): Skill[] {
    if (!names) return Array.from(this.skills.values());
    return names.flatMap((name) => {
      const skill = this.skills.get(name);
      if (!skill) console.warn(`Skill "${name}" is not loaded. Loaded: ${[...this.skills.keys()].join(', ') || 'none'}`);
      return skill ?? [];
    });
  }

  /**
   * The list of skills for a system prompt: names and descriptions, without the
   * instructions (Python parity: skills/prompt.py `generate_skills_xml`).
   */
  toPrompt(skillNames?: string[]): string {
    const skills = skillNames
      ? skillNames.map(n => this.skills.get(n)).filter(Boolean) as Skill[]
      : this.list();
    if (skills.length === 0) return '';
    const escape = (text: string) => text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const cut = (text: string) => (text.length > 1536 ? `${text.slice(0, 1535).trimEnd()}…` : text);
    return [
      '## Available Skills',
      '',
      '<available_skills>',
      ...skills.map(({ metadata: { name, description, whenToUse } }) =>
        `  <skill>\n    <name>${escape(name)}</name>\n    <description>${escape(cut([description, whenToUse].filter(Boolean).join(' ')))}</description>\n  </skill>`),
      '</available_skills>',
      '',
      'When a skill fits the task, read its instructions with read_skill_file before you do anything else, and follow them.',
    ].join('\n');
  }

  /**
   * Generate XML prompt with the full instructions of the skills
   */
  generatePrompt(skillNames?: string[]): string {
    const skillsToInclude = skillNames
      ? skillNames.map(n => this.skills.get(n)).filter(Boolean) as Skill[]
      : this.list();

    if (skillsToInclude.length === 0) return '';

    const parts = ['<skills>'];
    for (const skill of skillsToInclude) {
      parts.push(`  <skill name="${skill.metadata.name}">`);
      parts.push(`    <description>${skill.metadata.description}</description>`);
      parts.push(`    <instructions>${skill.instructions}</instructions>`);
      parts.push('  </skill>');
    }
    parts.push('</skills>');

    return parts.join('\n');
  }

  /**
   * Validate a skill
   */
  validate(skill: Skill): { valid: boolean; errors: string[] } {
    const errors: string[] = [];

    if (!skill.metadata.name) {
      errors.push('Missing required field: name');
    } else if (!/^[a-z0-9-]{1,64}$/.test(skill.metadata.name)) {
      errors.push('Invalid name: must be 1-64 lowercase chars, numbers, or hyphens');
    }

    if (!skill.metadata.description) {
      errors.push('Missing required field: description');
    } else if (skill.metadata.description.length > 1024) {
      errors.push('Description too long: max 1024 characters');
    }

    if (skill.instructions.length > 5000) {
      errors.push('Instructions too long: max 5000 characters');
    }

    return { valid: errors.length === 0, errors };
  }
}

/**
 * Create a skill manager
 */
export function createSkillManager(options?: SkillDiscoveryOptions): SkillManager {
  return new SkillManager(options);
}

// ============================================================================
// Python Parity: SkillProperties and SkillLoader
// ============================================================================

/**
 * Skill properties from SKILL.md frontmatter.
 * Python parity with praisonaiagents/skills/models.py SkillProperties.
 */
export interface SkillProperties {
  name: string;
  description: string;
  license?: string;
  compatibility?: string;
  allowedTools?: string;
  metadata: Record<string, string>;
  path?: string;
}

/**
 * Create SkillProperties with defaults.
 */
export function createSkillProperties(partial: Partial<SkillProperties> & { name: string; description: string }): SkillProperties {
  return {
    metadata: {},
    ...partial,
  };
}

/**
 * SkillLoader - Progressive skill loading.
 * Python parity with praisonaiagents/skills/loader.py SkillLoader.
 */
export class SkillLoader {
  private cache: Map<string, Skill> = new Map();

  /**
   * Load skill metadata only (Level 1 - ~100 tokens).
   */
  async loadMetadata(skillPath: string): Promise<SkillProperties> {
    const skillMdPath = findSkillMd(skillPath);
    if (!skillMdPath) {
      throw new Error(`SKILL.md not found at ${skillPath}`);
    }

    const content = fs.readFileSync(skillMdPath, 'utf-8');
    const skill = parseSkillFile(content);

    return {
      name: skill.metadata.name,
      description: skill.metadata.description,
      license: skill.metadata.license,
      compatibility: skill.metadata.compatibility,
      allowedTools: skill.metadata.allowedTools?.join(' '),
      metadata: skill.metadata.metadata || {},
      path: skillPath,
    };
  }

  /**
   * Load full skill with instructions (Level 2 - <5000 tokens).
   */
  async loadFull(skillPath: string): Promise<Skill> {
    if (this.cache.has(skillPath)) {
      return this.cache.get(skillPath)!;
    }

    const skillMdPath = findSkillMd(skillPath);
    if (!skillMdPath) {
      throw new Error(`SKILL.md not found at ${skillPath}`);
    }

    const content = fs.readFileSync(skillMdPath, 'utf-8');
    const skill = parseSkillFile(content);
    skill.path = skillPath;

    this.cache.set(skillPath, skill);
    return skill;
  }

  /**
   * Load skill resources (Level 3 - as needed).
   */
  async loadResources(skillPath: string): Promise<{
    scripts: string[];
    references: string[];
    assets: string[];
  }> {
    const result = {
      scripts: [] as string[],
      references: [] as string[],
      assets: [] as string[],
    };

    const scriptsPath = path.join(skillPath, 'scripts');
    const referencesPath = path.join(skillPath, 'references');
    const assetsPath = path.join(skillPath, 'assets');

    if (fs.existsSync(scriptsPath)) {
      result.scripts = fs.readdirSync(scriptsPath);
    }
    if (fs.existsSync(referencesPath)) {
      result.references = fs.readdirSync(referencesPath);
    }
    if (fs.existsSync(assetsPath)) {
      result.assets = fs.readdirSync(assetsPath);
    }

    return result;
  }

  /**
   * Clear the cache.
   */
  clearCache(): void {
    this.cache.clear();
  }
}

/**
 * Create a skill loader.
 */
export function createSkillLoader(): SkillLoader {
  return new SkillLoader();
}

// ============================================================================
// Python Parity: enums, parser, validator, discovery (module-level functions)
// ============================================================================
// Kept at the bottom: discovery.ts imports SkillLoader from this module, so
// the re-export must run after the class is defined.

export { SkillState, EnforcementLevel } from './models';
export { ParseError, findSkillMd, parseFrontmatter, parseYamlFrontmatter } from './parser';
export {
  validateSkill,
  validate,
  validateMetadata,
  ALLOWED_FIELDS,
  MAX_SKILL_NAME_LENGTH,
  MAX_DESCRIPTION_LENGTH,
  MAX_COMPATIBILITY_LENGTH,
} from './validator';
export {
  discoverSkills,
  discoverSkill,
  loadSkill,
  getDefaultSkillDirs,
  type RemoteSkillSource,
} from './discovery';

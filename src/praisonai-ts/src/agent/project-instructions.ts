/**
 * Project instruction files: `AGENTS.md`, `CLAUDE.md`, `.praisonai/rules/*.md`
 * and the like, for the system prompt (Python parity: `memory/rules_manager.py`).
 *
 * Node only, and loaded on the first turn of an agent. The files are read once
 * per agent; a project that has none costs a few directory lookups.
 */
import { existsSync, lstatSync, readdirSync, readFileSync, realpathSync, statSync } from 'fs';
import { homedir } from 'os';
import { basename, dirname, extname, isAbsolute, join, parse, relative, resolve, sep } from 'path';
import { fnmatch } from '../knowledge/indexing';
import { findDataDir } from '../utils/find-data-dir';
import { Logger } from '../utils/logger';

/** `rules: { ... }` of an Agent: which instruction files the model is given (Python `RulesConfig`). */
export interface ProjectInstructionsConfig {
  /** Read the instruction files of the project. Default: only when one of the other settings is given. */
  instructionFiles?: boolean;
  /** More files, as paths or globs, relative to the workspace. They come before the ones that are found. */
  files?: string[];
  /** Most characters of all files together (default 10,000). */
  charBudget?: number;
  /** The project's folder (default: the current directory). */
  workspacePath?: string;
}

export interface ProjectInstructions {
  /** The rules that always apply. */
  prompt: string;
  /** The rules that apply to files named in `text`. Absent when no rule is about certain files. */
  forFilesIn?(text: string): string;
}

interface Rule {
  name: string;
  description: string;
  content: string;
  activation: string;
  globs: string[];
  priority: number;
  file: string;
}

const MAX_TOTAL = 10_000;
const MAX_FILE = 12_000;
const MAX_IMPORT_DEPTH = 5;
const MAX_IMPORTS = 50;
const EXTENSIONS = ['.md', '.mdc', '.txt'];
const TOOL_DIRS = ['.claude', '.windsurf', '.cursor'];
const ROOT_FILES: Readonly<Record<string, string>> = {
  'CLAUDE.md': 'Claude Code memory instructions',
  'CLAUDE.local.md': 'Claude Code local overrides',
  'AGENTS.md': 'OpenAI Codex CLI instructions',
  'GEMINI.md': 'Gemini CLI memory instructions',
  '.cursorrules': 'Cursor IDE rules (legacy)',
  '.windsurfrules': 'Windsurf IDE rules (legacy)',
  'PRAISON.md': 'PraisonAI native instructions',
  'PRAISON.local.md': 'PraisonAI local overrides',
};

const list = (dir: string): string[] => { try { return existsSync(dir) ? readdirSync(dir) : []; } catch { return []; } };
const realpath = (path: string): string | undefined => { try { return realpathSync(path); } catch { return undefined; } };
const hasEntry = (path: string): boolean => { try { return lstatSync(path, { throwIfNoEntry: false }) !== undefined; } catch { return true; } };
/** Files that hold keys or passwords. What a rule includes goes to the model's provider. */
const KEY_FILE = /^\.env(?!\.(example|sample|template)$)(rc$|[._-]|$)|\.(env|pem|key|p8|p12|pfx|ppk|jks|keystore|kdbx)$|^id_(rsa|dsa|ecdsa|ed25519)(_sk)?$|^[._](netrc|npmrc|pypirc|pgpass|git-credentials|htpasswd)$|^credentials(\.json)?$/i;
const holdsKeys = (path: string): boolean => KEY_FILE.test(basename(path));
const isFile = (path: string): boolean => { try { return statSync(path).isFile(); } catch { return false; } };
const within = (path: string, root: string): boolean => {
  const inside = relative(root, path);
  return inside === '' || (inside !== '..' && !inside.startsWith(`..${sep}`) && !isAbsolute(inside));
};

/** Everything for the system prompt, or undefined when the project says nothing. */
export function loadProjectInstructions(config: ProjectInstructionsConfig = {}): ProjectInstructions | undefined {
  const { PRAISONAI_HOME, XDG_DATA_HOME } = process.env;
  const place = config.files?.length || config.workspacePath !== undefined ? undefined
    : [process.cwd(), homedir(), PRAISONAI_HOME, XDG_DATA_HOME].join('\n');
  if (place && nothingIn.get(place)?.every(([dir, changed]) => lastChange(dir) === changed)) return undefined;
  const loader = new Loader(config);
  const { rules, workspace } = loader.load();
  if (rules.length === 0) {
    const folders = place && loader.unchanged();
    if (folders) {
      if (nothingIn.size >= 100) nothingIn.clear();
      nothingIn.set(place, folders);
    }
    return undefined;
  }
  const budget = config.charBudget ?? MAX_TOTAL;
  const always = rules.filter((rule) => rule.activation === 'always' || rule.activation === 'ai_decision');
  const [text, used] = render(always, budget);
  const perFile = rules.filter((rule) => rule.activation === 'glob');
  announce(used, text);
  return {
    prompt: text && `## Rules (Guidelines you must follow)\n${text}`,
    forFilesIn: perFile.length === 0 ? undefined : (said) => {
      const paths = new Set(said.match(/(?<![\w./\\-])[\w./\\-]+\.[A-Za-z0-9]{1,8}/g)?.map((path) => path.replace(/\\/g, '/')));
      const matching = perFile.filter((rule) => rule.globs.some((glob) => [...paths].some((path) => matches(glob, path, workspace))));
      const [body] = render(matching, budget);
      return body && `## Path-Scoped Rules (apply to the files being worked on)\n${body}`;
    },
  };
}

/** The rules, the most important first, until `budget` characters are used. */
function render(rules: Rule[], budget: number): [string, string[]] {
  let text = '';
  const used: string[] = [];
  for (const { name, description, content, file } of rules) {
    if (!content.trim()) continue;
    const start = `${text ? '\n' : ''}## ${name}${description ? `: ${description}` : ''}\n`;
    const room = budget - text.length - start.length;
    const body = content.trim() + '\n';
    if (body.length <= room) {
      text += start + body;
      used.push(file);
      continue;
    }
    const marker = '\n... (truncated)';
    if (room > marker.length) {
      text += start + body.slice(0, room - marker.length) + marker;
      used.push(file);
    }
    break;
  }
  return [text, used];
}

const announced = new Set<string>();
/** Said once: the user may not know that these files are sent with every request. */
function announce(files: string[], text: string): void {
  const key = files.join('\n');
  if (!key || announced.has(key)) return;
  announced.add(key);
  void Logger.warnAlways(`Applied rules: ${files.join(', ')} (~${Math.ceil(text.length / 4)} tokens in each request; rules: false or PRAISONAI_INSTRUCTION_FILES=false turns this off)`);
}

function matches(glob: string, path: string, workspace: string): boolean {
  const pattern = glob.replace(/\\/g, '/');
  if (!pattern.includes('**')) return fnmatch(path, pattern);
  if (!path.includes('/') && pattern.includes('**/')) return fnmatch(path, pattern.slice(pattern.indexOf('**/') + 3));
  const given = isAbsolute(path) && !isAbsolute(pattern) ? relative(workspace, path).replace(/\\/g, '/') : path;
  return matchSegments(pattern.split('/'), given.replace(/^\.\//, '').split('/'));
}

/** `**` stands for any number of folders, or for everything below when it comes last. */
function matchSegments(pattern: string[], path: string[]): boolean {
  let reached = new Set([0]);
  for (const [i, segment] of pattern.entries()) {
    const next = new Set<number>();
    for (const at of reached) {
      if (segment === '**') {
        const last = i === pattern.length - 1;
        for (let to = last ? at + 1 : at; to <= path.length; to++) next.add(to);
      } else if (at < path.length && fnmatch(path[at], segment)) {
        next.add(at + 1);
      }
    }
    reached = next;
  }
  return reached.has(path.length);
}

/**
 * Places where nothing was found, with the folders that were looked at and when each
 * had last changed. A server may make an agent for every request, and most projects
 * have none of these files: while the folders stay as they were, that stays true.
 */
const nothingIn = new Map<string, [dir: string, changed: number][]>();
/** A folder that changed this recently may change again within the same tick of its clock (2 s on some disks). */
const SETTLED_MS = 3000;

/** `ctime`: unlike `mtime`, nothing can set it back. */
const lastChange = (dir: string): number | undefined => { try { return statSync(dir).ctimeMs; } catch { return undefined; } };

class Loader {
  /** The folders looked at so far, and when each had last changed. */
  private readonly folders = new Map<string, number | undefined>();
  /** Something was found that the folders alone do not tell about. */
  private more = false;
  private readonly workspace: string;
  private readonly gitRoot?: string;
  private readonly dataDir: string;
  private readonly userRules: string;
  private readonly rules = new Map<string, Rule>();

  constructor(private readonly config: ProjectInstructionsConfig) {
    this.dataDir = findDataDir({ existsSync: (path) => this.has(dirname(String(path)), basename(String(path))) }, { homedir }, { join, resolve });
    this.userRules = join(this.dataDir, 'rules');
    const folder = resolve(config.workspacePath ?? process.cwd());
    // Except on Windows the current directory has its real path already.
    this.workspace = config.workspacePath === undefined && sep === '/' ? folder : realpath(folder) ?? folder;
    for (let dir = this.workspace; ; dir = dirname(dir)) {
      if (dir !== parse(dir).root && this.has(dir, '.git')) { this.gitRoot = dir; break; }
      if (dir === dirname(dir)) break;
    }
  }

  load(): { rules: Rule[]; workspace: string } {
    const { workspace, gitRoot } = this;
    this.addRules('global', dirname(this.dataDir), basename(this.dataDir), -1000);

    // From the workspace up to the root of the repository: the nearer file comes first.
    const chain = [workspace];
    while (gitRoot && chain[chain.length - 1] !== gitRoot) chain.push(dirname(chain[chain.length - 1]));
    const seen = new Set<string>();
    for (const [depth, dir] of chain.entries()) {
      for (const name of Object.keys(ROOT_FILES)) {
        const file = this.has(dir, name) ? realpath(join(dir, name)) : undefined;
        if (!file || seen.has(file)) continue;
        this.more = true;
        seen.add(file);
        const rule = this.readRoot(file);
        if (rule) this.add(`${dir}:${rule.name}`, rule, -Math.floor((depth * 100) / Math.max(1, chain.length - 1)));
      }
    }

    this.addRules('workspace', workspace, '.praisonai');
    // Python leaves these out, though it reads those of the other tools.
    if (gitRoot && gitRoot !== workspace) this.addRules('gitroot', gitRoot, '.praisonai');
    for (const tool of TOOL_DIRS) {
      this.addRules(tool, workspace, tool, 50);
      if (gitRoot && gitRoot !== workspace) this.addRules(`gitroot${tool}`, gitRoot, tool);
    }
    this.addSubfolders();
    for (const file of this.config.files ?? []) this.addNamed(file);
    // Equal priorities keep the order in which they were found.
    return { rules: [...this.rules.values()].sort((a, b) => b.priority - a.priority), workspace };
  }

  /** The current directory may lie below the workspace: its own rules count more. */
  private addSubfolders(): void {
    const stop = this.gitRoot ?? this.workspace;
    if (this.config.workspacePath === undefined && stop === this.workspace) return;
    let dir = realpath(process.cwd()) ?? stop;
    if (!within(dir, stop)) return;
    for (; dir !== stop; dir = dirname(dir)) {
      this.addRules(`subdir:${dir}`, dir, '.praisonai', 100);
      for (const tool of TOOL_DIRS) this.addRules(`subdir${tool}:${dir}`, dir, tool, 150);
    }
  }

  /** A file that was found before, in the same folder by another way, counts once: as it was found last. */
  private add(key: string, rule: Rule, more: number): void {
    for (const [other, { file }] of this.rules) if (file === rule.file) this.rules.delete(other);
    this.rules.set(key, { ...rule, priority: rule.priority + more });
  }

  /** Whether `dir` holds `name`. */
  private has(dir: string, name: string): boolean {
    if (!this.folders.has(dir)) this.folders.set(dir, lastChange(dir));
    if (this.folders.get(dir) === undefined) return false;
    const path = join(dir, name);
    if (existsSync(path)) return true;
    // A link that leads nowhere may lead somewhere later, and the folder would not show it.
    if (hasEntry(path)) this.more = true;
    return false;
  }

  /** The folders to look at again before the next agent looks for files, when nothing at all was found. */
  unchanged(): [string, number][] | undefined {
    const now = Date.now();
    const seen = [...this.folders].filter((entry): entry is [string, number] => entry[1] !== undefined && now - entry[1] > SETTLED_MS);
    return this.more || seen.length < this.folders.size ? undefined : seen;
  }

  /** The rule files that a tool keeps in its folder below `dir`. */
  private addRules(scope: string, dir: string, tool: string, more = 0): void {
    if (!this.has(dir, tool) || !this.has(join(dir, tool), 'rules')) return;
    this.more = true;
    const folder = join(dir, tool, 'rules');
    for (const name of list(folder).sort()) {
      const file = EXTENSIONS.includes(extname(name)) ? realpath(join(folder, name)) : undefined;
      const rule = file && this.read(file, { name: parse(name).name, description: '', priority: 0 });
      if (rule) this.add(`${scope}:${rule.name}`, rule, more);
    }
  }

  /** One entry of `files`. */
  private addNamed(entry: string): void {
    const path = resolve(this.workspace, entry);
    const found = isFile(path) ? [path] : glob(path);
    if (found.length === 0) Logger.warnAlways(`rules.files: nothing was found for "${entry}" in ${this.workspace}`);
    for (const file of found.sort()) {
      const real = realpath(file);
      const rule = real && this.readRoot(real, true);
      if (!rule) continue;
      this.add(`file:${rule.file}`, rule, 200);
    }
  }

  private readRoot(file: string, named = false): Rule | undefined {
    const base = basename(file);
    const name = base.replace(/(?<=.)\.[^.]*$/, '').toLowerCase().replace(/^\./, '').replace(/\./g, '_');
    return this.read(file, {
      name,
      description: ROOT_FILES[base] ?? `Instructions from ${base}`,
      priority: name.endsWith('_local') ? 600 : 500,
    }, named);
  }

  private read(file: string, preset: Pick<Rule, 'name' | 'description' | 'priority'>, named = false): Rule | undefined {
    // A link in a project may lead to Markdown elsewhere, but not to any file of this computer.
    if (!isFile(file) || (!named && (holdsKeys(file) || (!this.inProject(file) && extname(file) !== '.md')))) return undefined;
    try {
      const text = readFileSync(file, 'utf8').replace(/^\uFEFF/, '');
      const { body, ...settings } = frontmatter(text);
      let content = this.withImports(body, dirname(file), [file], { left: MAX_IMPORTS });
      if (content.length > MAX_FILE) content = `${content.slice(0, MAX_FILE - 50)}\n\n... (truncated, exceeded ${MAX_FILE} char limit)`;
      return { activation: 'always', globs: [], ...preset, ...settings, content, file };
    } catch (error) {
      Logger.warnAlways(`Rules: ${file} could not be read: ${(error as Error).message}`);
      return undefined;
    }
  }

  private inProject(path: string): boolean {
    return [this.workspace, this.gitRoot, realpath(this.userRules)].some((root) => root !== undefined && within(path, root));
  }

  /** `@path/to/file` stands for the content of that file. Anything that is not a file stays as it is. */
  private withImports(text: string, from: string, open: string[], budget: { left: number }): string {
    if (open.length > MAX_IMPORT_DEPTH + 1) return text;
    return text.replace(/(?<!`)@((?:~\/)?[\w./-]+)(?!`)/g, (whole, written: string) => {
      const path = written.replace(/\.+$/, '');
      const end = written.slice(path.length);
      if (!/[/.]/.test(path) || budget.left <= 0) return whole;
      const target = path.startsWith('~/') ? join(homedir(), path.slice(2))
        : resolve(path.startsWith('./') ? from : this.workspace, path);
      const file = [target, ...(extname(target) ? [] : [`${target}.md`])].filter(isFile).map(realpath)[0];
      if (!file || open.includes(file)) return whole;
      const ofUser = !this.inProject(from) || within(from, realpath(this.userRules) ?? this.userRules);
      const allowed = this.inProject(file) || (ofUser && within(file, from))
        || (path.startsWith('~/') && within(file, realpath(homedir()) ?? homedir()) && (ofUser || extname(file) === '.md'));
      if (!allowed) {
        Logger.warnAlways(`Rules: @${path} was not included: ${file} is outside the project.`);
        return whole;
      }
      if (holdsKeys(target) || holdsKeys(file)) {
        Logger.warnAlways(`Rules: @${path} was not included: it may hold keys or passwords.`);
        return whole;
      }
      budget.left--;
      try {
        return this.withImports(readFileSync(file, 'utf8').replace(/^\uFEFF/, ''), dirname(file), [...open, file], budget) + end;
      } catch {
        return whole;
      }
    });
  }
}

/** Files that fit a path with `*`, `?`, `[...]` or `**` in it. */
function glob(path: string): string[] {
  const { root } = parse(path);
  let found = [root];
  const segments = path.slice(root.length).split(sep);
  for (const [i, segment] of segments.entries()) {
    const last = i === segments.length - 1;
    if (segment === '**') found = found.flatMap(foldersBelow);
    else if (!/[*?[]/.test(segment)) found = found.map((dir) => join(dir, segment));
    else found = found.flatMap((dir) => list(dir).filter((name) => fnmatch(name, segment)).map((name) => join(dir, name)));
    if (last) found = found.filter(isFile);
  }
  return [...new Set(found)];
}

function foldersBelow(dir: string): string[] {
  let entries: import('fs').Dirent[];
  try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return []; }
  const folders = entries.filter((entry) => entry.isDirectory() && entry.name !== 'node_modules' && entry.name !== '.git');
  return [dir, ...folders.flatMap((entry) => foldersBelow(join(dir, entry.name)))];
}

/**
 * The settings above a rule. A block that cannot be read makes the rule
 * `manual`, as in Python: its text is not sent to every request by mistake.
 */
function frontmatter(text: string): Partial<Pick<Rule, 'description' | 'globs' | 'activation' | 'priority'>> & { body: string } {
  const lines = text.split(/\r?\n/);
  const end = lines[0].trimEnd() === '---' ? lines.findIndex((line, i) => i > 0 && line.trimEnd() === '---') : -1;
  if (end === -1) return { body: text };
  const body = lines.slice(end + 1).join('\n').trim() || text;
  const values = new Map<string, string | string[]>();
  let key = '';
  for (const line of lines.slice(1, end)) {
    if (/^\s*(#|$)/.test(line)) continue;
    const item = /^\s*-\s+(.*)$/.exec(line);
    const pair = /^([\w-]+):(?:\s+(.*))?$/.exec(line);
    const before = values.get(key);
    if (pair) values.set(key = pair[1], scalarOrList(pair[2] ?? ''));
    else if (item && key && (before === '' || Array.isArray(before))) values.set(key, [...(before || []), scalar(item[1])]);
    else if (/^\s/.test(line) && typeof before === 'string') values.set(key, `${before.replace(/^[>|][+-]?$/, '')} ${line.trim()}`.trim());
    else return { body: text, activation: 'manual' };
  }
  const { description, globs, activation, priority } = Object.fromEntries(values);
  if ((priority !== undefined && !/^[+-]?\d+$/.test(String(priority))) || (globs !== undefined && globs !== '' && !Array.isArray(globs))) {
    return { body: text, activation: 'manual' };
  }
  return {
    body,
    ...(typeof description === 'string' && { description }),
    ...(Array.isArray(globs) && { globs }),
    ...(activation !== undefined && { activation: String(activation) }),
    ...(priority !== undefined && { priority: Number(priority) }),
  };
}

function scalar(value: string): string {
  const quoted = /^(["'])(.*)\1\s*(?:#.*)?$/.exec(value.trim());
  return quoted ? quoted[2] : value.replace(/\s+#.*$/, '').trim();
}

function scalarOrList(value: string): string | string[] {
  const inline = /^\[(.*)\]\s*(?:#.*)?$/.exec(value.trim());
  if (!inline) return scalar(value);
  return inline[1].trim() ? inline[1].split(',').map(scalar).filter(Boolean) : [];
}

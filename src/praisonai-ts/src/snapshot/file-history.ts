/**
 * The files of a project before and after each run of an agent, so that
 * `agent.undo()` can bring back what the run changed, and only that
 * (Python parity: `praisonaiagents/snapshot`, which puts every file back).
 *
 * Node only. Git does the work, in a private repository outside the project:
 * the project's own `.git`, its index, hooks and settings are never touched,
 * and the project does not have to use git. What the project's `.gitignore`
 * names is neither saved nor changed.
 */
import { spawn } from 'child_process';
import { createHash } from 'crypto';
import { lstatSync, mkdtempSync, readlinkSync, rmSync, writeFileSync } from 'fs';
import { mkdir, readdir, rm } from 'fs/promises';
import { hostname, tmpdir } from 'os';
import { join, relative, isAbsolute, resolve, sep } from 'path';
import { buildChildEnv } from '../utils/child-env';
import { Logger } from '../utils/logger';

/** What happened to one file (Python `FileDiff`). */
export interface FileDiff {
  path: string;
  additions: number;
  deletions: number;
  /** The change in git's unified format. */
  diffContent: string;
  status: 'added' | 'modified' | 'deleted';
}

const TIMEOUT_MS = 60_000;
const NEVER_SAVED = ['__pycache__', '*.pyc', '.DS_Store', 'node_modules', '.env', 'venv', '.venv'];

/** One run: the files before it and, once it ended, after it. */
export interface SavedRun {
  before: string;
  after?: string;
  /** What the last undo or redo moved; the next one moves no more than that. Unset: all that the run changed. */
  paths?: Set<string>;
}

/** A file in two trees: mode and content id in each, or undefined where there is none. */
interface Change { from?: string; to?: string }
const isRepository = (entry?: string) => entry?.startsWith('160000 ') ?? false;
const isInside = (path: string, folder: string) => path.startsWith(`${folder}/`);

/**
 * The start of the names of this process's repositories: where the process id
 * is valid, and that id. A signal ends a process without its 'exit' event, so
 * the next one to come along removes what is left.
 */
function namePrefix(): { place: string; name: string } {
  let place = hostname();
  try { place += readlinkSync('/proc/self/ns/pid'); } catch { /* not Linux */ }
  place = `praisonai-snapshot-${createHash('sha256').update(place).digest('hex').slice(0, 8)}-`;
  return { place, name: `${place}${process.pid}-` };
}

async function removeLeftovers(parent: string, place: string): Promise<void> {
  for (const name of await readdir(parent)) {
    const pid = name.startsWith(place) ? parseInt(name.slice(place.length), 10) : 0;
    if (!pid) continue;
    try {
      process.kill(pid, 0); // signal 0 only asks whether the process is there
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ESRCH') await rm(join(parent, name), { recursive: true, force: true }).catch(() => { /* not ours */ });
    }
  }
}

/** Repositories of this process, removed when it ends. */
const repositories = new Set<string>();
function removeAtExit(dir: string): void {
  if (repositories.size === 0) {
    process.once('exit', () => { for (const one of repositories) rmSync(one, { recursive: true, force: true }); });
  }
  repositories.add(dir);
}

export class FileHistory {
  private readonly root: string;
  private readonly parent: string;
  private repository?: string;
  /** Paths that git ignored when a run began. They stay out, also when the run edits `.gitignore`. */
  private readonly ignored = new Set<string>();
  private undoable: SavedRun[] = [];
  private redoable: SavedRun[] = [];
  private readonly running = new Set<SavedRun>();
  private queue: Promise<unknown> = Promise.resolve();

  /** @param snapshotDir - Where the private repository goes (default: the system's folder for temporary files). */
  constructor(projectPath: string = process.cwd(), snapshotDir?: string) {
    this.root = resolve(projectPath);
    this.parent = resolve(snapshotDir ?? tmpdir());
  }

  /** Save the files as they are: the state the next `undo()` returns to. Give the result to {@link end}. */
  begin(): Promise<SavedRun> {
    return this.inTurn(async () => {
      const before = await this.saveOrForget(true);
      // While runs overlap nobody can tell their changes apart: the earlier one's end here.
      const last = this.undoable[this.undoable.length - 1];
      if (last && this.undoable.some((one) => this.running.has(one))) last.after = before;
      const run: SavedRun = { before };
      this.undoable.push(run);
      this.running.add(run);
      this.redoable = [];
      return run;
    });
  }

  /** The run is over: what changes from now on is not its work, and `undo()` leaves it alone. */
  end(run: SavedRun): Promise<void> {
    return this.inTurn(async () => {
      this.running.delete(run);
      if (!this.undoable.includes(run)) return; // undone meanwhile
      const after = await this.saveOrForget();
      this.undoable[this.undoable.length - 1].after = after;
    });
  }

  /** Take back what the last run changed. False when there is no run, or nothing of it could be taken back. */
  undo(): Promise<boolean> {
    return this.inTurn(() => this.move('undo'));
  }

  /** Bring back what the last `undo()` took away. */
  redo(): Promise<boolean> {
    return this.inTurn(() => this.move('redo'));
  }

  /** What changed since before the first run that can still be undone. */
  diff(): Promise<FileDiff[]> {
    return this.inTurn(async () => {
      const from = this.undoable[0]?.before;
      if (!from) return [];
      const range = ['-r', '--no-renames', from, await this.save()];
      const [statuses, counts, patches] = await Promise.all([
        this.git(['diff-tree', '--name-status', '-z', ...range]),
        this.git(['diff-tree', '--numstat', '-z', ...range]),
        this.git(['diff-tree', '-p', '--no-ext-diff', '--no-textconv', '--no-color', ...range]),
      ]);
      const status = statuses.split('\0');
      const lines = counts.split('\0').filter(Boolean).map((line) => line.split('\t'));
      // A line of a file starts with ' ', '+' or '-', so this only matches git's own headers.
      const parts = patches.split(/^(?=diff --git )/m);
      return lines.map(([added, removed, ...path], i): FileDiff => {
        const kind = status[i * 2];
        // A file that became a link is written as one removed and one added.
        const patch = kind === 'T' ? parts.splice(0, 2).join('') : parts.shift() ?? '';
        return {
          path: path.join('\t'),
          additions: Number(added) || 0, // '-' for a binary file
          deletions: Number(removed) || 0,
          diffContent: patch,
          status: kind === 'A' ? 'added' : kind === 'D' ? 'deleted' : 'modified',
        };
      });
    });
  }

  /**
   * Put the files that a run changed into their state before it (`undo`) or after it (`redo`).
   * One that is no longer as the run, or the undo, left it was changed by somebody else, and stays.
   */
  private async move(what: 'undo' | 'redo'): Promise<boolean> {
    const [source, other] = what === 'undo' ? [this.undoable, this.redoable] : [this.redoable, this.undoable];
    const run = source[source.length - 1];
    if (!run) return false;
    const now = await this.save();
    const after = this.running.has(run) ? now : run.after!;
    const [from, to] = what === 'undo' ? [after, run.before] : [run.before, after];
    const changes = await this.compare(from, to);
    const since = await this.compare(from, now);
    const inTheWay = [...since].filter(([, change]) => change.to).map(([path]) => path);
    for (const [path, change] of changes) {
      // A repository inside the folder is left alone.
      if (isRepository(change.from)) inTheWay.push(path);
      if (isRepository(change.from) || isRepository(change.to) || (run.paths && !run.paths.has(path))) changes.delete(path);
    }

    const moved = new Map<string, Change>();
    const kept: string[] = [];
    for (const [path, change] of changes) {
      const later = since.get(path);
      if (later && later.to === change.to) continue; // it is so already
      const hasRoom = !change.to
        || (!inTheWay.some((one) => isInside(one, path) || isInside(path, one)) && !(await this.isTaken(path, changes)));
      if (!later && hasRoom) moved.set(path, change);
      else kept.push(path);
    }
    if (moved.size > 0) await this.apply(now, moved);
    source.pop();
    if (kept.length > 0) {
      const names = kept.slice(0, 10).join(', ') + (kept.length > 10 ? ` and ${kept.length - 10} more` : '');
      await Logger.warnAlways(`${what}() left these files as they are, because they were changed after the ${what === 'undo' ? 'run' : 'undo'}: ${names}`);
      if (moved.size === 0) return false;
    }
    other.push({ before: run.before, after, paths: new Set(moved.keys()) });
    return true;
  }

  /** The files that differ between two trees. */
  private async compare(from: string, to: string): Promise<Map<string, Change>> {
    const parts = (await this.git(['diff-tree', '-r', '-z', '--raw', '--no-renames', '--no-abbrev', from, to])).split('\0');
    const changes = new Map<string, Change>();
    for (let i = 0; i + 1 < parts.length; i += 2) {
      const [oldMode, newMode, oldId, newId] = parts[i].slice(1).split(' ');
      changes.set(parts[i + 1], {
        from: oldMode === '000000' ? undefined : `${oldMode} ${oldId}`,
        to: newMode === '000000' ? undefined : `${newMode} ${newId}`,
      });
    }
    return changes;
  }

  /** Whether something that git does not save, an ignored file for one, is where `path` has to go. */
  private async isTaken(path: string, changes: Map<string, Change>): Promise<boolean> {
    if (changes.get(path)!.from) return false; // the run's own file
    const parts = path.split('/');
    for (let i = 1; i <= parts.length; i++) {
      const place = parts.slice(0, i).join('/');
      const there = lstatSync(join(this.root, place), { throwIfNoEntry: false });
      if (!there) return false;
      if (there.isDirectory() && i < parts.length) continue;
      if (!there.isDirectory()) return !changes.get(place)?.from;
    }
    return (await this.git(['ls-files', '-z', '--others', '--', path])) !== '';
  }

  /** Change these files, in the folder and in the index, or none of them. */
  private async apply(now: string, changes: Map<string, Change>): Promise<void> {
    const index = join(this.repository!, 'index-of-move');
    await this.git(['read-tree', now], '', undefined, index);
    const lines = [...changes].map(([path, { to }]) => `${to ?? `0 ${'0'.repeat(40)}`}\t${path}\0`);
    await this.git(['update-index', '-z', '--index-info'], lines.join(''), undefined, index);
    const goal = (await this.git(['write-tree'], '', undefined, index)).trim();
    await this.git(['read-tree', '-m', '-u', now, goal]);
  }

  /** {@link save}, or forget every run when it fails: an undo must not skip one and take back two of them. */
  private async saveOrForget(beforeRun = false): Promise<string> {
    try {
      return await this.save(beforeRun);
    } catch (error) {
      this.undoable = [];
      this.redoable = [];
      throw error;
    }
  }

  /** The files as a git tree. */
  private async save(beforeRun = false): Promise<string> {
    if (!this.repository) await this.create();
    if (beforeRun) {
      const ignored = await this.git(['ls-files', '-z', '--others', '--ignored', '--exclude-standard', '--directory']);
      for (const path of ignored.split('\0')) if (path) this.ignored.add(path.replace(/\/$/, ''));
    }
    // For a repository inside the folder that is already in the index, git would run its programs (filters, a monitor)
    // to see what changed. As a new entry it is only read.
    const links = (await this.git(['ls-files', '-z', '--stage'])).split('\0').filter((line) => line.startsWith('160000 '));
    if (links.length > 0) {
      const paths = links.map((line) => `${line.slice(line.indexOf('\t') + 1)}\0`).join('');
      await this.git(['update-index', '--force-remove', '-z', '--stdin'], paths);
    }
    await this.git(['add', '--all', '.']);
    if (this.ignored.size > 0) {
      await this.git(
        ['rm', '-r', '-q', '-f', '--cached', '--ignore-unmatch', '--pathspec-from-file=-', '--pathspec-file-nul'],
        [...this.ignored].join('\0'),
      );
    }
    return (await this.git(['write-tree'])).trim();
  }

  private async create(): Promise<void> {
    await mkdir(this.parent, { recursive: true });
    const { place, name } = namePrefix();
    await removeLeftovers(this.parent, place).catch(() => { /* a folder that cannot be listed */ });
    const repository = mkdtempSync(join(this.parent, name)); // readable by this user only
    removeAtExit(repository);
    await this.git(['init', '-q', '--template='], undefined, repository);
    const inside = relative(this.root, repository);
    const own = inside && !inside.startsWith('..') && !isAbsolute(inside) ? [`/${inside.split(sep).join('/')}`] : [];
    await mkdir(join(repository, 'info'), { recursive: true });
    writeFileSync(join(repository, 'info', 'exclude'), [...NEVER_SAVED, ...own].join('\n') + '\n');
    // Every byte as it is, whatever the project's .gitattributes say.
    writeFileSync(join(repository, 'info', 'attributes'), '* -text -ident -filter -working-tree-encoding\n');
    this.repository = repository;
  }

  private git(args: string[], input = '', repository = this.repository!, index?: string): Promise<string> {
    // Built from a few named variables: a GIT_* of the caller must not reach this git.
    const own = {
      GIT_DIR: repository,
      GIT_WORK_TREE: this.root,
      ...(index && { GIT_INDEX_FILE: index }),
      GIT_CONFIG_NOSYSTEM: '1',
      GIT_CONFIG_GLOBAL: process.platform === 'win32' ? 'NUL' : '/dev/null',
      GIT_LITERAL_PATHSPECS: '1',
      GIT_TERMINAL_PROMPT: '0',
      LC_ALL: 'C',
    };
    const settings = [
      'core.autocrlf=false', 'core.longpaths=true', 'core.bare=false', 'advice.addEmbeddedRepo=false',
      // Also passed on to a git that this one starts in a repository inside the folder.
      `core.hooksPath=${own.GIT_CONFIG_GLOBAL}`, 'core.fsmonitor=false', 'submodule.recurse=false',
    ];
    return new Promise((done, fail) => {
      const child = spawn('git', [...settings.flatMap((s) => ['-c', s]), ...args], { cwd: this.root, env: buildChildEnv(own), windowsHide: true });
      const timer = setTimeout(() => child.kill(), TIMEOUT_MS);
      const out: Buffer[] = [];
      let err = '';
      child.stdout.on('data', (chunk) => out.push(chunk));
      child.stderr.on('data', (chunk) => { err = (err + chunk).slice(-2000); });
      child.stdin.on('error', () => { /* git ended before it read everything */ });
      child.on('error', (error: NodeJS.ErrnoException) => {
        clearTimeout(timer);
        fail(error.code === 'ENOENT' ? new Error('git was not found') : error);
      });
      child.on('close', (code, signal) => {
        clearTimeout(timer);
        if (code === 0) done(Buffer.concat(out).toString('utf8'));
        else fail(new Error(signal ? `git ${args[0]} took more than ${TIMEOUT_MS / 1000} seconds` : `git ${args[0]} failed: ${err.trim()}`));
      });
      child.stdin.end(input);
    });
  }

  /** One after the other: they share an index. */
  private inTurn<T>(work: () => Promise<T>): Promise<T> {
    const result = this.queue.then(work);
    this.queue = result.catch(() => { /* reported to the caller */ });
    return result;
  }
}

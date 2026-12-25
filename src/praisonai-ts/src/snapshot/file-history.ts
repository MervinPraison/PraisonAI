/**
 * The files of a project before each run of an agent, so that `agent.undo()`
 * can bring them back (Python parity: `praisonaiagents/snapshot`).
 *
 * Node only. Git does the work, in a private repository outside the project:
 * the project's own `.git`, its index, hooks and settings are never touched,
 * and the project does not have to use git. What the project's `.gitignore`
 * names is neither saved nor changed.
 */
import { spawn } from 'child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'fs';
import { mkdir } from 'fs/promises';
import { tmpdir } from 'os';
import { join, relative, isAbsolute, resolve, sep } from 'path';
import { buildChildEnv } from '../utils/child-env';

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
  private undoable: string[] = [];
  private redoable: string[] = [];
  private queue: Promise<unknown> = Promise.resolve();

  /** @param snapshotDir - Where the private repository goes (default: the system's folder for temporary files). */
  constructor(projectPath: string = process.cwd(), snapshotDir?: string) {
    this.root = resolve(projectPath);
    this.parent = resolve(snapshotDir ?? tmpdir());
  }

  /** Save the files as they are: the state the next `undo()` returns to. */
  begin(): Promise<void> {
    return this.inTurn(async () => {
      try {
        const tree = await this.save(true);
        this.undoable.push(tree);
        this.redoable = [];
      } catch (error) {
        // An undo must not skip a run and take back two of them.
        this.undoable = [];
        this.redoable = [];
        throw error;
      }
    });
  }

  /** Take back the last run. False when there is none. */
  undo(): Promise<boolean> {
    return this.inTurn(() => this.move(this.undoable, this.redoable));
  }

  /** Bring back what the last `undo()` took away. */
  redo(): Promise<boolean> {
    return this.inTurn(() => this.move(this.redoable, this.undoable));
  }

  /** What changed since before the first run that can still be undone. */
  diff(): Promise<FileDiff[]> {
    return this.inTurn(async () => {
      const [from] = this.undoable;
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

  private async move(from: string[], to: string[]): Promise<boolean> {
    const target = from[from.length - 1];
    if (!target) return false;
    const now = await this.save();
    await this.git(['read-tree', '--reset', '-u', target]);
    from.pop();
    to.push(now);
    return true;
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
    const repository = mkdtempSync(join(this.parent, 'praisonai-snapshot-')); // readable by this user only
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

  private git(args: string[], input = '', repository = this.repository!): Promise<string> {
    // Built from a few named variables: a GIT_* of the caller must not reach this git.
    const own = {
      GIT_DIR: repository,
      GIT_WORK_TREE: this.root,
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

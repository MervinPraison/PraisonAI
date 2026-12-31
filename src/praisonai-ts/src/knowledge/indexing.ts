/**
 * Incremental Indexing Infrastructure for PraisonAI Agents.
 *
 * Port of `praisonaiagents/knowledge/indexing.py`.
 *
 * Provides:
 * - CorpusStats: Statistics about indexed corpus
 * - IndexResult: Result of indexing operation
 * - IgnoreMatcher: .praisonignore pattern matching
 * - FileTracker: File hash/mtime tracking for incremental updates
 *
 * No heavy imports - only Node stdlib.
 *
 * Serialised shapes (`toDict()`, the FileTracker state file) keep the Python
 * snake_case keys so the JSON written by either runtime is readable by the
 * other. Constructor/method parameters use camelCase.
 */

import * as fs from 'fs';
import * as path from 'path';
import { createHash } from 'crypto';

/**
 * Strategy thresholds based on corpus size.
 * Mirrors `STRATEGY_THRESHOLDS` in indexing.py:24-30.
 */
export const STRATEGY_THRESHOLDS: Record<number, string> = {
  10: 'direct', // < 10 files: load all
  100: 'basic', // < 100 files: semantic search only
  1000: 'hybrid', // < 1000 files: keyword + semantic
  10000: 'reranked', // < 10000 files: hybrid + rerank
  100000: 'compressed', // < 100000 files: reranked + compression
};

/** Strategy for corpora above every threshold. indexing.py:31 */
export const DEFAULT_STRATEGY = 'hierarchical'; // > 100000 files

/**
 * Default extensions scanned by `CorpusStats.fromDirectory`. indexing.py:87-90
 */
export const DEFAULT_CORPUS_EXTENSIONS: readonly string[] = [
  '.txt', '.md', '.py', '.js', '.ts', '.json', '.yaml', '.yml',
  '.html', '.css', '.csv', '.xml', '.rst', '.pdf', '.docx',
];

/**
 * Simple token estimation (~4 chars per token).
 * Mirrors the Python `estimate_tokens` heuristic in `rag/budget.py`.
 */
export function estimateTokensSimple(text: string): number {
  if (!text) {
    return 0;
  }
  return Math.floor(text.length / 4) + 1;
}

// ---------------------------------------------------------------------------
// fnmatch port
// ---------------------------------------------------------------------------

function globClassEnd(pattern: string, start: number): number {
  let j = start + 1;
  if (pattern[j] === '!') j += 1;
  if (pattern[j] === ']') j += 1;
  return pattern.indexOf(']', j);
}

/**
 * Translate a shell-style pattern to a RegExp source, following Python's
 * `fnmatch.translate`: `*` matches any run of characters (including `/`),
 * `?` matches one character, `[seq]` / `[!seq]` are character classes and
 * everything else is literal. The result anchors to the whole string.
 */
export function fnmatchTranslate(pattern: string): string {
  let i = 0;
  const n = pattern.length;
  let res = '';
  while (i < n) {
    const c = pattern[i];
    i += 1;
    if (c === '*') {
      res += '.*';
    } else if (c === '?') {
      res += '.';
    } else if (c === '[') {
      const end = globClassEnd(pattern, i - 1);
      if (end === -1) {
        res += '\\[';
      } else {
        let stuff = pattern.slice(i, end);
        // Escape a literal backslash or the closing bracket in a class.
        stuff = stuff.replace(/\\/g, '\\\\').replace(/\]/g, '\\]');
        if (stuff.startsWith('!')) {
          stuff = '^' + stuff.slice(1);
        } else if (stuff.startsWith('^')) {
          stuff = '\\' + stuff;
        }
        i = end + 1;
        res += '[' + stuff + ']';
      }
    } else {
      res += escapeRegExp(c);
    }
  }
  return '^(?:' + res + ')$';
}

/**
 * Shell-style pattern match with Python `fnmatch.fnmatch` semantics
 * (case-sensitive, as on POSIX).
 */
export function fnmatch(name: string, pattern: string): boolean {
  try {
    return new RegExp(fnmatchTranslate(pattern), 's').test(name);
  } catch {
    return false;
  }
}

/** Escape a string for literal use inside a RegExp (Python `re.escape`). */
function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\\/]/g, '\\$&');
}

// ---------------------------------------------------------------------------
// CorpusStats
// ---------------------------------------------------------------------------

/** Constructor options for {@link CorpusStats}. indexing.py:56-60 */
export interface CorpusStatsOptions {
  /** Number of files in corpus (Python `file_count`, default 0). */
  fileCount?: number;
  /** Number of chunks created (Python `chunk_count`, default 0). */
  chunkCount?: number;
  /** Estimated total tokens (Python `total_tokens`, default 0). */
  totalTokens?: number;
  /** ISO timestamp of last indexing (Python `indexed_at`, default None). */
  indexedAt?: string | null;
  /** Path to corpus root (Python `path`, default None). */
  path?: string | null;
}

/** Serialised form produced by `CorpusStats.toDict()`. indexing.py:117-124 */
export interface CorpusStatsDict {
  file_count: number;
  chunk_count: number;
  total_tokens: number;
  indexed_at: string | null;
  path: string | null;
  strategy_recommendation: string;
}

/**
 * Statistics about an indexed corpus.
 *
 * Used for strategy selection and monitoring.
 * Port of `CorpusStats` (indexing.py:41-135).
 */
export class CorpusStats {
  fileCount: number;
  chunkCount: number;
  totalTokens: number;
  indexedAt: string | null;
  path: string | null;

  /**
   * @param options - dataclass fields, all optional. indexing.py:56-60
   */
  constructor(options: CorpusStatsOptions = {}) {
    this.fileCount = options.fileCount ?? 0;
    this.chunkCount = options.chunkCount ?? 0;
    this.totalTokens = options.totalTokens ?? 0;
    this.indexedAt = options.indexedAt ?? null;
    this.path = options.path ?? null;
  }

  /**
   * Recommend retrieval strategy based on corpus size.
   * Port of the `strategy_recommendation` property (indexing.py:62-68).
   */
  get strategyRecommendation(): string {
    const thresholds = Object.keys(STRATEGY_THRESHOLDS)
      .map(Number)
      .sort((a, b) => a - b);
    for (const threshold of thresholds) {
      if (this.fileCount < threshold) {
        return STRATEGY_THRESHOLDS[threshold];
      }
    }
    return DEFAULT_STRATEGY;
  }

  /**
   * Create CorpusStats from a directory scan.
   * Port of `CorpusStats.from_directory` (indexing.py:70-113).
   *
   * @param path - Directory path to scan
   * @param extensions - Optional list of extensions to include
   *   (default: {@link DEFAULT_CORPUS_EXTENSIONS})
   * @returns CorpusStats with file count and token estimate
   */
  static fromDirectory(dirPath: string, extensions: string[] | null = null): CorpusStats {
    const allowed = new Set(extensions ?? DEFAULT_CORPUS_EXTENSIONS);

    let fileCount = 0;
    let totalTokens = 0;

    for (const filePath of walkFiles(dirPath)) {
      const ext = path.extname(filePath).toLowerCase();
      if (allowed.has(ext)) {
        fileCount += 1;
        try {
          const size = fs.statSync(filePath).size;
          // Rough estimate: 4 chars per token
          totalTokens += Math.floor(size / 4);
        } catch {
          // Unreadable file: counted but contributes no tokens (Python `except OSError: pass`)
        }
      }
    }

    return new CorpusStats({
      fileCount,
      totalTokens,
      path: dirPath,
      indexedAt: new Date().toISOString(),
    });
  }

  /** Convert to dictionary. Port of `to_dict` (indexing.py:115-124). */
  toDict(): CorpusStatsDict {
    return {
      file_count: this.fileCount,
      chunk_count: this.chunkCount,
      total_tokens: this.totalTokens,
      indexed_at: this.indexedAt,
      path: this.path,
      strategy_recommendation: this.strategyRecommendation,
    };
  }

  /** Create from dictionary. Port of `from_dict` (indexing.py:126-135). */
  static fromDict(data: Partial<CorpusStatsDict> & Record<string, any>): CorpusStats {
    return new CorpusStats({
      fileCount: data.file_count ?? 0,
      chunkCount: data.chunk_count ?? 0,
      totalTokens: data.total_tokens ?? 0,
      indexedAt: data.indexed_at ?? null,
      path: data.path ?? null,
    });
  }
}

/**
 * Yield every regular file below `root`, recursively (`os.walk` equivalent).
 * A missing or unreadable directory yields nothing, as `os.walk` does.
 */
function* walkFiles(root: string): Generator<string> {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(root, { withFileTypes: true });
  } catch {
    return;
  }
  for (const entry of entries) {
    const full = path.join(root, entry.name);
    if (entry.isDirectory()) {
      yield* walkFiles(full);
    } else if (entry.isFile()) {
      yield full;
    }
  }
}

// ---------------------------------------------------------------------------
// IndexResult
// ---------------------------------------------------------------------------

/** Constructor options for {@link IndexResult}. indexing.py:152-158 */
export interface IndexResultOptions {
  /** Whether indexing succeeded (Python `success`, default True). */
  success?: boolean;
  /** Number of files indexed (Python `files_indexed`, default 0). */
  filesIndexed?: number;
  /** Number of files skipped as unchanged (Python `files_skipped`, default 0). */
  filesSkipped?: number;
  /** Number of chunks created (Python `chunks_created`, default 0). */
  chunksCreated?: number;
  /** Error messages (Python `errors`, default []). */
  errors?: string[];
  /** Time taken for indexing (Python `duration_seconds`, default 0.0). */
  durationSeconds?: number;
  /** Stats about the indexed corpus (Python `corpus_stats`, default None). */
  corpusStats?: CorpusStats | null;
}

/** Serialised form produced by `IndexResult.toDict()`. indexing.py:167-176 */
export interface IndexResultDict {
  success: boolean;
  files_indexed: number;
  files_skipped: number;
  chunks_created: number;
  total_files: number;
  errors: string[];
  duration_seconds: number;
  corpus_stats: CorpusStatsDict | null;
}

/**
 * Result of an indexing operation.
 * Port of `IndexResult` (indexing.py:138-176).
 */
export class IndexResult {
  success: boolean;
  filesIndexed: number;
  filesSkipped: number;
  chunksCreated: number;
  errors: string[];
  durationSeconds: number;
  corpusStats: CorpusStats | null;

  /**
   * @param options - dataclass fields, all optional. indexing.py:152-158
   */
  constructor(options: IndexResultOptions = {}) {
    this.success = options.success ?? true;
    this.filesIndexed = options.filesIndexed ?? 0;
    this.filesSkipped = options.filesSkipped ?? 0;
    this.chunksCreated = options.chunksCreated ?? 0;
    this.errors = options.errors ?? [];
    this.durationSeconds = options.durationSeconds ?? 0.0;
    this.corpusStats = options.corpusStats ?? null;
  }

  /** Total files processed (indexed + skipped). indexing.py:160-163 */
  get totalFiles(): number {
    return this.filesIndexed + this.filesSkipped;
  }

  /** Convert to dictionary. Port of `to_dict` (indexing.py:165-176). */
  toDict(): IndexResultDict {
    return {
      success: this.success,
      files_indexed: this.filesIndexed,
      files_skipped: this.filesSkipped,
      chunks_created: this.chunksCreated,
      total_files: this.totalFiles,
      errors: this.errors,
      duration_seconds: this.durationSeconds,
      corpus_stats: this.corpusStats ? this.corpusStats.toDict() : null,
    };
  }
}

// ---------------------------------------------------------------------------
// IgnoreMatcher
// ---------------------------------------------------------------------------

/**
 * Matcher for .praisonignore patterns.
 *
 * Supports gitignore-style patterns:
 * - `*` matches any sequence of characters except `/`
 * - `**` matches any path segments
 * - `/` at the start or in the middle ties a pattern to the root folder
 * - a pattern that matches a folder covers everything in it
 * - `\` makes the next character plain
 * - `!` negates a pattern
 * - `#` starts a comment
 *
 * Port of `IgnoreMatcher` (indexing.py:179-323).
 */
export class IgnoreMatcher {
  private readonly rules: string[] = [];

  /**
   * Initialize with patterns. indexing.py:190-208
   *
   * @param patterns - List of gitignore-style patterns (default None)
   */
  constructor(patterns: string[] | null = null) {
    if (patterns) {
      for (const raw of patterns) {
        let pattern = raw.trim();
        // Spaces at the end do not count, except one after a backslash
        if (/(?:^|[^\\])(?:\\\\)*\\$/.test(pattern) && raw.trimStart().startsWith(`${pattern} `)) {
          pattern += ' ';
        }
        if (pattern.startsWith('#') || ['', '!', '/', '!/'].includes(pattern)) {
          continue;
        }
        this.rules.push(pattern);
      }
    }
  }

  /**
   * Check if path should be ignored. Port of `should_ignore` (indexing.py:210-237).
   *
   * @param filePath - Path to check (relative or absolute)
   * @param isFolder - The path names a folder, so a rule such as `build/` matches it
   * @returns True if path should be ignored
   */
  shouldIgnore(filePath: string, isFolder = false): boolean {
    // Normalize path
    const normalized = filePath.replace(/\\/g, '/');

    const folder = normalized.slice(0, Math.max(normalized.lastIndexOf('/'), 0));

    // The last rule that matches decides, as in gitignore.
    // A rule that keeps a folder undoes the rules that ignore that folder, not
    // those that ignore the file itself.
    let folderKept = false;
    for (let index = this.rules.length - 1; index >= 0; index--) {
      const keeps = this.rules[index].startsWith('!');
      const pattern = keeps ? this.rules[index].slice(1) : this.rules[index];
      if (!this.matches(normalized, pattern, isFolder)) continue;
      // "!*/" brings back folders only: it says nothing about the files in them.
      if (keeps && pattern.endsWith('/') && !isFolder && /[*?[]/.test(pattern)) continue;
      const throughFolder = pattern.includes('/') && !pattern.startsWith('/') && !pattern.endsWith('/')
        && !pattern.includes('**') && folder !== '' && this.matches(folder, pattern, true);
      if (throughFolder && (keeps || folderKept)) {
        folderKept = true;
        continue;
      }
      return !keeps;
    }
    return false;
  }

  /** Check if the pattern matches the path or one of its folders. */
  private matches(filePath: string, pattern: string, isFolder: boolean): boolean {
    // As in git, only a pattern without a slash matches at every depth.
    const anchored = pattern.slice(0, -1).includes('/') ? pattern : `**/${pattern}`;
    return this.matchesRecursive(filePath, anchored, isFolder);
  }

  private matchesRecursive(filePath: string, pattern: string, isFolder: boolean): boolean {
    while (filePath.startsWith('./')) filePath = filePath.slice(2);
    if (pattern.startsWith('/')) pattern = pattern.slice(1);
    const directoryOnly = pattern.endsWith('/');
    if (directoryOnly) pattern = pattern.slice(0, -1);

    type Token =
      | { kind: 'directories' | 'globstar' | 'star' | 'wildcard' }
      | { kind: 'literal'; value: string }
      | { kind: 'class'; regex: RegExp };
    const tokens: Token[] = [];
    let i = 0;
    while (i < pattern.length) {
      if (pattern[i] === '\\') {
        // No path holds a backslash, so one at the very end matches nothing.
        const next = pattern.codePointAt(i + 1);
        const value = next === undefined ? '\\' : String.fromCodePoint(next);
        tokens.push({ kind: 'literal', value });
        i += 1 + value.length;
        continue;
      }
      if (pattern.startsWith('**', i)) {
        if ((i === 0 || pattern[i - 1] === '/') && pattern.startsWith('**/', i)) {
          tokens.push({ kind: 'directories' });
          i += 3;
        } else {
          tokens.push({ kind: 'globstar' });
          i += 2;
        }
        continue;
      }
      // Python matches Unicode code points, including astral characters.
      const char = String.fromCodePoint(pattern.codePointAt(i)!);
      if (char === '[') {
        const end = globClassEnd(pattern, i);
        if (end !== -1) {
          try {
            const regex = new RegExp(fnmatchTranslate(pattern.slice(i, end + 1)), 'u');
            tokens.push({ kind: 'class', regex });
          } catch {
            return false;
          }
          i = end + 1;
          continue;
        }
      }
      if (char === '*' || char === '?') {
        tokens.push({ kind: char === '*' ? 'star' : 'wildcard' });
      } else {
        tokens.push({ kind: 'literal', value: char });
      }
      i += char.length;
    }

    // Each row records which path suffixes match the remaining tokens.
    // A match can end at a slash to include an ignored directory's descendants.
    const path = Array.from(filePath);
    const size = path.length;
    let reachable = path.map(char => char === '/');
    reachable.push(isFolder || !directoryOnly);
    for (let t = tokens.length - 1; t >= 0; t--) {
      const token = tokens[t];
      const row = new Array<boolean>(size + 1).fill(false);
      if (token.kind === 'directories') {
        row[size] = reachable[size];
        let throughDirectory = false;
        for (let j = size - 1; j >= 0; j--) {
          if (path[j] === '/') throughDirectory ||= reachable[j + 1];
          row[j] = reachable[j] || throughDirectory;
        }
      } else if (token.kind === 'star' || token.kind === 'globstar') {
        row[size] = reachable[size];
        for (let j = size - 1; j >= 0; j--) {
          const canConsume = token.kind === 'globstar' || path[j] !== '/';
          row[j] = reachable[j] || (canConsume && row[j + 1]);
        }
      } else {
        for (let j = 0; j < size; j++) {
          if (!reachable[j + 1]) continue;
          const char = path[j];
          if (token.kind === 'literal') {
            row[j] = char === token.value;
          } else if (char !== '/') {
            row[j] = token.kind === 'wildcard' || (token.kind === 'class' && token.regex.test(char));
          }
        }
      }
      reachable = row;
    }
    if (reachable[0]) return true;

    // Keep relative paths anchored and accept absolute paths at boundaries.
    const absolute = filePath.startsWith('/') || /^[A-Za-z]:\//.test(filePath);
    return absolute && path.some((char, j) => j + 1 < size && char === '/' && reachable[j + 1]);
  }

  /**
   * Load patterns from file. Port of `from_file` (indexing.py:271-288).
   * An unreadable file yields an empty matcher.
   *
   * @param filepath - Path to .praisonignore file
   */
  static fromFile(filepath: string): IgnoreMatcher {
    let patterns: string[] = [];
    try {
      patterns = fs.readFileSync(filepath, 'utf-8').split(/\r?\n/);
    } catch {
      // Missing/unreadable file: no patterns (Python `except (OSError, IOError): pass`)
    }
    return new IgnoreMatcher(patterns);
  }

  /**
   * Auto-detect and load .praisonignore from directory; also reads .gitignore.
   * Port of `from_directory` (indexing.py:290-323).
   *
   * @param directory - Directory to search
   */
  static fromDirectory(directory: string): IgnoreMatcher {
    const patterns: string[] = [];
    for (const name of ['.praisonignore', '.gitignore']) {
      const candidate = path.join(directory, name);
      if (fs.existsSync(candidate)) {
        try {
          patterns.push(...fs.readFileSync(candidate, 'utf-8').split(/\r?\n/));
        } catch {
          // Unreadable: skip this file
        }
      }
    }
    return new IgnoreMatcher(patterns);
  }
}

// ---------------------------------------------------------------------------
// FileTracker
// ---------------------------------------------------------------------------

/**
 * Record returned by `FileTracker.getFileInfo()` and persisted in the state
 * file. Keys are the Python names (indexing.py:363-368, 382) so state files
 * are interchangeable between runtimes.
 */
export interface FileInfo {
  path: string;
  hash: string;
  /** Modification time in seconds (Python `st_mtime`). */
  mtime: number;
  size: number;
  memory_ids?: string[];
  [key: string]: any;
}

/** Files at or above this size are fingerprinted by mtime+size instead of SHA-256. indexing.py:356 */
const HASH_SIZE_LIMIT = 1024 * 1024; // 1MB

/**
 * Track file hashes and modification times for incremental indexing.
 *
 * Persists state to a JSON file for cross-session tracking.
 * Port of `FileTracker` (indexing.py:326-451).
 */
export class FileTracker {
  private readonly stateFile: string | null;
  private readonly root: string | null;
  // Without a prototype, so a file named `__proto__` is a record like any other.
  private tracked: Record<string, FileInfo> = Object.create(null);

  /**
   * Initialize tracker. indexing.py:333-341
   *
   * @param stateFile - Path to state file for persistence (default None)
   * @param root - Folder that the records name their files from, so that they still count after
   *   a move or when the path is written differently. Without it a file is known by its path as given.
   */
  constructor(stateFile: string | null = null, root: string | null = null) {
    this.stateFile = stateFile;
    this.root = root;
  }

  private key(filepath: string): string {
    return this.root ? path.relative(this.root, filepath) || '.' : filepath;
  }

  /**
   * Get file information (hash, mtime, size). Port of `get_file_info` (indexing.py:343-368).
   * Throws (like `os.stat`) if the file does not exist.
   *
   * @param filepath - Path to file
   */
  getFileInfo(filepath: string): FileInfo {
    const stat = fs.statSync(filepath);
    const mtime = stat.mtimeMs / 1000;

    // Calculate hash for small files, use mtime+size for large files
    let fileHash: string;
    if (stat.size < HASH_SIZE_LIMIT) {
      fileHash = createHash('sha256').update(fs.readFileSync(filepath)).digest('hex');
    } else {
      // For large files, use mtime + size as proxy
      fileHash = `${mtime}:${stat.size}`;
    }

    return {
      path: filepath,
      hash: fileHash,
      mtime,
      size: stat.size,
    };
  }

  /**
   * Mark file as indexed. Port of `mark_indexed` (indexing.py:370-383).
   *
   * @param filepath - Path to file
   * @param info - File info from `getFileInfo()`
   * @param memoryIds - Optional list of vector-store memory IDs produced for this
   *   file, so a later re-index can delete stale chunks before re-adding.
   */
  markIndexed(filepath: string, info: FileInfo, memoryIds: string[] | null = null): void {
    const record: FileInfo = { ...info };
    if (memoryIds !== null && memoryIds !== undefined) {
      record.memory_ids = [...memoryIds];
    }
    this.tracked[this.key(filepath)] = record;
  }

  /** Return the memory IDs previously stored for a file (empty if none). indexing.py:385-390 */
  getMemoryIds(filepath: string): string[] {
    const tracked = this.tracked[this.key(filepath)];
    if (!tracked) {
      return [];
    }
    return [...(tracked.memory_ids ?? [])];
  }

  /**
   * Check if file has changed since last indexing. Port of `has_changed` (indexing.py:392-419).
   *
   * @param filepath - Path to file
   * @returns True if file is new, changed, or no longer readable
   */
  hasChanged(filepath: string): boolean {
    if (!(this.key(filepath) in this.tracked)) {
      return true;
    }

    try {
      const current = this.getFileInfo(filepath);
      const tracked = this.tracked[this.key(filepath)];

      // Compare hash
      if (current.hash !== tracked.hash) {
        return true;
      }

      // Compare mtime as backup
      if (current.mtime !== tracked.mtime) {
        return true;
      }

      return false;
    } catch {
      return true;
    }
  }

  /** The path of every file that has a record. Port of `files`. */
  files(): string[] {
    const root = this.root;
    return Object.keys(this.tracked).map((key) => (root ? path.join(root, key) : key));
  }

  /** The same as `files()`. */
  trackedPaths(): string[] {
    return this.files();
  }

  /** Stop tracking a file. Port of `forget`. */
  forget(filepath: string): void {
    delete this.tracked[this.key(filepath)];
  }

  /**
   * Save state to file. Port of `save` (indexing.py:421-431).
   * Write failures are swallowed, as in Python.
   */
  save(): void {
    if (!this.stateFile) {
      return;
    }

    try {
      const dir = path.dirname(this.stateFile);
      // Python's `os.makedirs(os.path.dirname(...))` fails on a bare filename;
      // `path.dirname` returns "." here, which mkdirSync accepts.
      fs.mkdirSync(dir, { recursive: true });
      fs.writeFileSync(this.stateFile, JSON.stringify(this.tracked, null, 2), 'utf-8');
    } catch {
      // Ignore write failures
    }
  }

  /**
   * Load state from file. Port of `load` (indexing.py:433-442).
   * A missing file is a no-op; a corrupt file resets the tracker.
   */
  load(): void {
    if (!this.stateFile || !fs.existsSync(this.stateFile)) {
      return;
    }

    try {
      const parsed = JSON.parse(fs.readFileSync(this.stateFile, 'utf-8'));
      this.tracked = Object.assign(
        Object.create(null),
        parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {},
      );
    } catch {
      this.tracked = Object.create(null);
    }
  }

  /** Clear all tracked files and remove the state file. Port of `clear` (indexing.py:444-451). */
  clear(): void {
    this.tracked = Object.create(null);
    if (this.stateFile && fs.existsSync(this.stateFile)) {
      try {
        fs.unlinkSync(this.stateFile);
      } catch {
        // Ignore removal failures
      }
    }
  }
}

/**
 * The folder that file, coding and shell tools work in, and what they have read
 * there. One is made for each agent, so that a tool notices when another agent
 * or a person changed a file after this agent read it.
 */
import { createHash } from 'crypto';
import * as fs from 'fs';
import * as path from 'path';
import { ToolApprovalDeniedError, approvedArguments } from '../../ai/tool-approval';
import { resolveWorkspacePath } from '../../utils/safe-path';
import type { ToolContext } from '../decorator';
import { isSecretFile } from './secret-files';

export interface LocalToolOptions {
  /** The folder the tools stay inside. Default: the current folder. */
  root?: string;
}

/** A file larger than this is not loaded as a whole. */
export const MAX_FILE_BYTES = 20 * 1024 * 1024;

/** The text of a file, and what is needed to write it back the same way. */
export interface TextFile {
  /** With `\n` line ends when every line of the file ends in `\r\n`. */
  text: string;
  bom: boolean;
  crlf: boolean;
}

export class Workspace {
  private readonly given?: string;
  /** Path -> hash of the content this agent last read or wrote. */
  private readonly seen = new Map<string, string>();

  constructor(options: LocalToolOptions = {}) {
    this.given = options.root;
  }

  get root(): string {
    return fs.realpathSync(this.given ?? process.cwd());
  }

  /** The absolute path of a file in the folder. Throws when it is outside. */
  resolve(given: string): string {
    return resolveWorkspacePath(this.root, given);
  }

  /** The same, but a path that names a link stays that link. Its folder must be in the workspace. */
  resolveEntry(given: string): string {
    return resolveWorkspacePath(this.root, given, true);
  }

  /**
   * Ask a person before `tool` reads `given`, when that is a file of keys or passwords. Gives the
   * arguments to go on with, and throws on a refusal. An approval of the agent's own counts when
   * the path it was asked about says what the file is, so not for `notes.txt` that links to `.env`.
   */
  async askForSecret<T extends object>(tool: string, args: T, given: string, context?: ToolContext): Promise<T> {
    const target = this.resolve(given);
    return fs.statSync(target, { throwIfNoEntry: false })?.isFile() ? this.askAbout(tool, args, given, target, this.show(target), context) : args;
  }

  /** The same for the file `target`, shown as `name`, wherever it is. */
  async askAbout<T extends object>(tool: string, args: T, given: string, target: string, name: string, context?: ToolContext): Promise<T> {
    const named = isSecretFile(given);
    if (!(named || isSecretFile(target)) || (named && context?.approved)) return args;
    const reason = `${name} can hold keys or passwords, so ${tool} needs approval to read it`;
    try {
      return await approvedArguments({ toolName: tool, input: args, reason, riskLevel: 'high' }, context);
    } catch (error) {
      if (error instanceof ToolApprovalDeniedError) error.message += `. ${reason}.`;
      throw error;
    }
  }

  /** A path as the model should see and use it. */
  show(target: string): string {
    return path.relative(this.root, target).split(path.sep).join('/') || '.';
  }

  /** Read a text file for the model or for an edit. */
  read(target: string): TextFile {
    const stat = fs.statSync(target, { throwIfNoEntry: false });
    if (!stat) throw new Error(`File not found: ${this.show(target)}.${this.lookAlikes(target)}`);
    if (stat.isDirectory()) throw new Error(`${this.show(target)} is a folder, not a file`);
    if (!stat.isFile()) throw new Error(`${this.show(target)} is not a regular file`);
    if (stat.size > MAX_FILE_BYTES) throw new Error(`${this.show(target)} is too large to read (${stat.size} bytes)`);
    const file = decode(fs.readFileSync(target));
    if (!file) throw new Error(`${this.show(target)} is not a UTF-8 text file`);
    return file;
  }

  /** Remember that the model knows this content. */
  remember(target: string, text: string): void {
    this.seen.set(target, hash(text));
  }

  forget(target: string): void {
    this.seen.delete(target);
  }

  /** Throws when the file was read earlier and is different now. */
  assertUnchanged(target: string, text: string | undefined, name?: string): void {
    const known = this.seen.get(target);
    if (known !== undefined && (text === undefined || known !== hash(text))) {
      throw new Error(`${name ?? this.show(target)} changed since it was read. Read it again first, or pass force: true.`);
    }
  }

  /** Whether the agent has read or written this file. */
  knows(target: string): boolean {
    return this.seen.has(target);
  }

  /** Whether the agent knows a file whose path starts with `start`. */
  hasSeen(start: string): boolean {
    return [...this.seen.keys()].some((path) => path.startsWith(start));
  }

  /** `assertUnchanged` for a file that is about to be replaced or removed. */
  assertUnchangedOnDisk(target: string): void {
    if (!this.seen.has(target) || !fs.existsSync(target)) return;
    this.assertUnchanged(target, decode(fs.readFileSync(target))?.text ?? '');
  }

  private lookAlikes(target: string): string {
    try {
      const near = nearNames(path.basename(target), fs.readdirSync(path.dirname(target)));
      return near.length ? ` Did you mean ${near.map((entry) => this.show(path.join(path.dirname(target), entry))).join(', ')}?` : '';
    } catch {
      return '';
    }
  }
}

/** Up to three of `entries` that may have been meant by `name`. */
export function nearNames(name: string, entries: string[]): string[] {
  const wanted = name.toLowerCase();
  const stem = wanted.replace(/\.[^.]*$/, '');
  return entries.filter((entry) => entry.toLowerCase() === wanted || (stem.length > 2 && entry.toLowerCase().includes(stem))).slice(0, 3);
}

const hash = (text: string): string => createHash('sha256').update(text).digest('hex');

/** Undefined for anything that is not UTF-8 text: an edit would damage it. */
export function decode(bytes: Buffer): TextFile | undefined {
  if (bytes.includes(0)) return undefined;
  let text: string;
  try {
    text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch {
    return undefined;
  }
  const bom = text.startsWith('\uFEFF');
  if (bom) text = text.slice(1);
  const crlf = text.includes('\r\n') && !/(^|[^\r])\n/.test(text);
  return { text: crlf ? text.replace(/\r\n/g, '\n') : text, bom, crlf };
}

export function encode({ text, bom, crlf }: TextFile): Buffer {
  const body = crlf ? text.replace(/\r?\n/g, '\r\n') : text;
  return Buffer.from((bom ? '\uFEFF' : '') + body, 'utf8');
}

/** A JSON Schema for an object, written short: `{ name: ['string', 'What it is'] }`, with `?` for optional ones. */
export function fields(spec: Record<string, [type: string, description: string, extra?: Record<string, unknown>]>) {
  const required = Object.keys(spec).filter((name) => !name.endsWith('?'));
  const properties = Object.fromEntries(Object.entries(spec).map(([name, [type, description, extra]]) =>
    [name.replace(/\?$/, ''), { type, description, ...extra }]));
  return { type: 'object' as const, properties, required };
}

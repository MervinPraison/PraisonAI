/**
 * The folder of the file and coding tools in the place of `toolsRunOn`, a container or a cloud sandbox. All it has
 * there is a shell, perhaps that of a small image, so it uses only what busybox has too. The rules are those of
 * {@link Workspace}: nothing outside the folder that commands start in, no secrets without a yes, and no change to a
 * file that is not as the agent last saw it.
 */
import { posix } from 'path';
import { untilAborted } from '../../agent/cancelled';
import { shellQuote, type ExecResult } from '../../compute/types';
import type { RunOnPlace } from '../../compute/tool-place';
import { checkArguments } from '../../schema/check-arguments';
import { randomUUID } from '../../utils/uuid';
import type { FunctionTool, ToolContext } from '../decorator';
import { SKIPPED, ignoredBy } from './walk';
import { MAX_FILE_BYTES, decode, encode, nearNames, type TextFile, type Workspace } from './workspace';

/** Characters of base64 in one command, which Linux limits to 128 kB. */
const SENT = 96_000;
/** Providers keep up to 10 MB of what a command prints. */
const FETCHED_BYTES = 6 * 1024 * 1024;
const MAX_FOUND = 50_000;
/** Of what `stat` said. Docker leaves out the middle of an output over 10 MB. */
const MAX_LISTED = 8 * 1024 * 1024;
export const CUT = '[There are too many files here, and not all were looked at. Use a narrower path.]';
const MAX_SEARCHED = 64 * 1024 * 1024;
const SECONDS = 120;

/**
 * Functions for the commands below. `real` and `entry` set `$real` to a path without links, and `entry` keeps a link at
 * its end; the last parts need not exist. A path ends in `//` in the output, which no path has inside. `$n` says
 * which of the given paths an error is about.
 */
const PRELUDE = `set -e
export LC_ALL=C
root=$(pwd -P)
n=0
fail() { printf '!%s %s\\n' $n "$1"; exit 90; }
say() { printf '%s//\\n' "$1"; }
real() {
  p=$1; rest=
  while [ ! -d "$p" ]; do
    if [ -L "$p" ]; then
      [ -e "$p" ] || fail "broken \${p##*/}"
      to=$(readlink "$p") || fail 'needs readlink'
      case $to in /*) p=$to ;; *) p=\${p%/*}/$to ;; esac
    else
      rest=/\${p##*/}$rest
      p=\${p%/*}
      [ -n "$p" ] || p=/
    fi
  done
  real=$(cd -P -- "$p" && pwd -P)
  real=\${real%/}$rest
  [ -n "$real" ] || real=/
  case \${real%/}/ in "\${root%/}"/*) ;; *) fail outside ;; esac
}
entry() {
  if [ "$1" = "$root" ]; then real=$root; return; fi
  last=\${1##*/}; p=\${1%/*}
  real "\${p:-/}"
  real=\${real%/}/$last
}
stats() {
  if stat -c %s / >/dev/null 2>&1; then how=-c; form='%f %s %Y %y %n//'
  elif stat -f %z / >/dev/null 2>&1; then how=-f; form='%Xp %z %Fm %N//'
  else fail 'needs stat'; fi
}
`;

/** Sets `$given` to a path that a model chose, with `..` taken away as `path.resolve()` does. */
function given(path: unknown): string {
  if (typeof path !== 'string' || !path.trim() || path.includes('\0')) throw new Error(`Invalid path ${JSON.stringify(path)}`);
  const home = /^~(?=$|\/)/.test(path);
  const plain = posix.normalize(home ? `.${path.slice(1)}` : path).replace(/(.)\/+$/, '$1');
  if (plain.startsWith('/')) return `given=${shellQuote(plain.replace(/^\/+/, '/'))}\n`;
  const parts = plain.split('/').filter((part) => part !== '.');
  const up = parts.lastIndexOf('..') + 1;
  const below = parts.slice(up).map((part) => `/${part}`).join('');
  // eslint-disable-next-line no-template-curly-in-string -- of the shell
  return `given=${home ? '${HOME:-/root}' : '$root'}; given=\${given%/}\n${'given=${given%/*}\n'.repeat(up)}given=$given${shellQuote(below)}; [ -n "$given" ] || given=/\n`;
}

interface Found {
  /** Absolute. */
  path: string;
  type: 'file' | 'directory' | 'other';
  size: number;
  modified: Date;
}

function readStats(output: string): Found[] {
  const found: Found[] = [];
  // The parts of a second are in the date in words, or behind the seconds. A small image leaves them out.
  for (const [, mode, size, seconds, date, path] of output.matchAll(/([0-9a-f]+) (\d+) (-?\d+)([^/\n]*) (\/[\s\S]*?)\/\/\n/gi)) {
    const kind = parseInt(mode, 16) & 0xf000;
    found.push({
      path: path.replace('/./', '/'), type: kind === 0x8000 ? 'file' : kind === 0x4000 ? 'directory' : 'other',
      size: Number(size), modified: new Date(Number(seconds) * 1000 + Number(/\.\d+/.exec(date)?.[0] ?? 0) * 1000),
    });
  }
  return found;
}

/** The first `count` paths that a command said, each with `//` at its end, and the output after them. */
function said(output: string, count: number): string[] {
  const parts: string[] = [];
  let from = 0;
  for (let to = output.indexOf('//\n'); to >= 0 && parts.length < count; to = output.indexOf('//\n', from)) {
    parts.push(output.slice(from, to));
    from = to + 3;
  }
  return [...parts, output.slice(from)];
}

/** The order of `walk()`: the files of a folder, then what is below it. */
function inWalkOrder(a: string, b: string): number {
  const x = a.split('/'), y = b.split('/');
  let i = 0;
  while (x[i] === y[i] && i < x.length) i++;
  return Number(i < x.length - 1) - Number(i < y.length - 1) || (x[i] < y[i] ? -1 : 1);
}

/** A file or folder there. */
interface There {
  /** Without links, and absolute. */
  path: string;
  /** As the model should see and use it. */
  name: string;
}

export interface FileThere extends There, Found {
  /** To the searched folder. */
  relative: string;
}

const nameOf = (path: string, root: string) => posix.relative(root, path) || '.';

export class FolderOnPlace {
  /** Whether the last command has ended. After a cancellation it may still be on its way. */
  private over = true;

  constructor(
    private readonly workspace: Workspace,
    private readonly execute: Parameters<RunOnPlace>[1],
    readonly placeName: string,
    private readonly context?: ToolContext,
  ) {}

  /** The same without the end of a cancelled run: for what undoes and cleans up. */
  regardless(): FolderOnPlace {
    return new FolderOnPlace(this.workspace, this.execute, this.placeName);
  }

  /**
   * What `script` printed. `about` are the paths that the model gave, for the words of an error. A place cannot stop a
   * command before its time, so a cancelled run does not wait for one that only reads. A `change` is waited for.
   */
  async run(script: string, about: string[] = [], { seconds = SECONDS, change = false } = {}): Promise<string> {
    const signal = this.context?.signal;
    signal?.throwIfAborted();
    const work = this.execute(PRELUDE + script, seconds);
    this.over = false;
    const ended = () => { this.over = true; };
    work.then(ended, ended);
    const result = await (change ? work : untilAborted(work, signal));
    if (result.exitCode !== 0 || result.timedOut) throw this.failure(result, about, seconds);
    return result.stdout;
  }

  private failure({ stdout, stderr, exitCode, timedOut }: ExecResult, about: string[], seconds: number): Error {
    if (timedOut) return Object.assign(new Error(`${this.placeName} did not finish within ${seconds} seconds`), { code: 'TIMEOUT' });
    const [, n = '0', word = '', rest = ''] = (exitCode === 90 && /(?:^|\n)!(\d) (\w+) ?([^\n]*)\n?$/.exec(stdout)) || [];
    const path = about[Number(n)];
    switch (word) {
      case 'outside': return new Error(`Path ${JSON.stringify(path)} is outside the working folder`);
      case 'missing': return Object.assign(new Error(`File not found: ${path}`), { code: 'ENOENT' });
      case 'folder': return new Error(`${path} is a folder, not a file`);
      case 'irregular': return new Error(`${path} is not a file`);
      case 'nofolder': return new Error(`Folder not found: ${path}`);
      case 'nopath': return new Error(`Path not found: ${path}`);
      case 'root': return new Error('The working folder itself cannot be copied, moved or deleted');
      case 'same': return new Error('Source and destination are the same file');
      case 'broken': return new Error(`${rest} is a broken link`);
      case 'needs': return new Error(`${rest} is not installed in the image`);
      default: return new Error(stderr.trim().slice(-500) || stdout.trim().slice(-500) || `The command failed in ${this.placeName} (exit ${exitCode})`);
    }
  }

  private async fetch(path: string): Promise<There & { bytes: Buffer }> {
    const output = await this.run(`${given(path)}real "$given"
say "$root"; say "$real"
if [ ! -e "$real" ]; then say 0; echo gone; ls -a "\${real%/*}/" 2>/dev/null || :; exit 0; fi
[ ! -d "$real" ] || fail folder
[ -f "$real" ] || fail irregular
size=$(($(wc -c < "$real"))); say $size; echo .
[ $size -gt ${FETCHED_BYTES} ] || base64 < "$real"
`, [path]);
    const [root, target, length, rest] = said(output, 3);
    const name = nameOf(target, root);
    if (rest.startsWith('gone\n')) {
      const near = nearNames(posix.basename(target), rest.split('\n')).map((entry) => nameOf(posix.join(posix.dirname(target), entry), root));
      throw Object.assign(new Error(`File not found: ${name}.${near.length ? ` Did you mean ${near.join(', ')}?` : ''}`), { code: 'ENOENT' });
    }
    const size = Number(length);
    if (size > MAX_FILE_BYTES) throw Object.assign(new Error(`${name} is too large to read (${size} bytes)`), { code: 'TOO_LARGE' });
    const pieces = [Buffer.from(rest.slice(2), 'base64')];
    for (let at = 0; size > FETCHED_BYTES && at < size; at += FETCHED_BYTES) {
      pieces.push(Buffer.from(await this.run(`tail -c +${at + 1} ${shellQuote(target)} | head -c ${FETCHED_BYTES} | base64\n`), 'base64'));
    }
    const bytes = Buffer.concat(pieces);
    if (bytes.length !== size) throw new Error(`${name} did not arrive whole from ${this.placeName} (${bytes.length} of ${size} bytes)`);
    return { path: target, name, bytes };
  }

  /** What is at `path`, without its content. As an `entry`, a link is not followed. */
  async locate(path: string, how: 'real' | 'entry' = 'real'): Promise<There & { is: '' | 'file' | 'other' }> {
    const [root, target, is] = said(await this.run(`${given(path)}${how} "$given"
say "$root"; say "$real"
if [ -f "$real" ]; then say file; elif [ -e "$real" ]; then say other; else say ''; fi
`, [path]), 3);
    return { path: target, name: nameOf(target, root), is: is as 'file' };
  }

  /** Read a text file for the model or for an edit. */
  async read(path: string): Promise<There & TextFile> {
    const { bytes, ...there } = await this.fetch(path);
    const file = decode(bytes);
    if (!file) throw new Error(`${there.name} is not a UTF-8 text file`);
    return { ...there, ...file };
  }

  /** As `Workspace.askForSecret()`: the arguments to go on with. */
  askForSecret<T extends object>(tool: string, args: T, path: string, there: There): Promise<T> {
    return this.workspace.askAbout(tool, args, path, there.path, there.name, this.context);
  }

  /** `there` was read, or written by the agent itself. */
  remember({ path }: There, text: string): void {
    this.workspace.remember(this.key(path), text);
  }

  /** Without `content` the file is too large to read, so it is not as the agent knows it. */
  assertUnchanged({ path, name }: There, content?: Buffer | string): void {
    const text = Buffer.isBuffer(content) ? decode(content)?.text ?? '' : content;
    this.workspace.assertUnchanged(this.key(path), text, name);
  }

  /** Two containers can have the same name and the same paths, but each has its own `execute`. */
  private key(path = ''): string {
    let id = placeIds.get(this.execute);
    if (!id) placeIds.set(this.execute, id = randomUUID());
    return `${id}:${path}`;
  }

  /** Without a file that the agent knows, there is nothing to compare. */
  private get hasRead(): boolean {
    return this.workspace.hasSeen(this.key());
  }

  /** `assertUnchanged` for a file that is about to be replaced or removed. `path` is without links. */
  private async assertUnchangedThere(path: string): Promise<void> {
    if (!this.workspace.knows(this.key(path))) return;
    const there = await this.look(path);
    if (there.exists) this.assertUnchanged(there, there.bytes);
  }

  /**
   * Send `bytes` to the file `$tmp`, which `name` sets and `make` creates, and then run `end`. After an error, `clean`
   * removes it. `$late` is set when `end` may still be on its way, because a cancelled run does not wait for it.
   */
  private async send(
    bytes: Buffer, { name, make, end, clean }: Record<'name' | 'make' | 'end' | 'clean', string>, about: string[], options: { seconds?: number; change?: boolean },
  ): Promise<string> {
    this.context?.signal?.throwIfAborted();
    const text = bytes.toString('base64');
    let sent = `${name}\n${make}`;
    try {
      for (let at = 0; ; at += SENT) {
        const last = at + SENT >= text.length;
        const output = await this.run(`${sent}
printf %s '${text.slice(at, at + SENT)}' | base64 -d >> "$tmp"
${last ? end : 'say "$tmp"'}
`, about, last ? options : { change: true });
        if (last) return output;
        sent = `tmp=${shellQuote(said(output, 1)[0])}`;
      }
    } catch (error) {
      const cleanUp = (late: boolean) =>
        this.regardless().run(`${name}\nlate=${late ? 'yes' : ''}\n${clean}\n`, [], { seconds: 20 }).catch(() => undefined); // the first error says more
      const late = !this.over;
      await cleanUp(late);
      // It ended in the meantime, so nobody takes away what was left for it.
      if (late && this.over) await cleanUp(false);
      throw error;
    }
  }

  /** Create a file, or replace its content. It keeps its mode, and what was there stays until all of the new content has arrived. */
  async write(path: string, content: Buffer | TextFile): Promise<There> {
    const bytes = Buffer.isBuffer(content) ? content : encode(content);
    const find = `${given(path)}real "$given"\n[ ! -d "$real" ] || fail folder\n`;
    const output = await this.send(bytes, {
      name: `${find}tmp=\${real%/*}/.praisonai-${randomUUID()}`,
      make: `mkdir -p -- "\${real%/*}/"\n[ ! -e "$real" ] || cp -p -- "$real" "$tmp"\n: > "$tmp"`,
      end: `${find}mv -f -- "$tmp" "$real" 2>/dev/null || { cat "$tmp" > "$real"; rm -f -- "$tmp"; }\nsay "$root"; say "$real"`,
      clean: 'rm -f -- "$tmp"',
    }, [path], { change: true });
    const [root, target] = said(output, 2);
    return { path: target, name: nameOf(target, root) };
  }

  /** `write()` for a file that the agent may have read before. */
  async replace(path: string, text: string, force?: boolean): Promise<void> {
    if (!force && this.hasRead) await this.assertUnchangedThere((await this.locate(path)).path);
    const file = { text, bom: false, crlf: false };
    this.remember(await this.write(path, file), decode(encode(file))?.text ?? '');
  }

  /** What `stat` said, with names from the working folder. */
  private stats(output: string, root: string): FileThere[] {
    return readStats(output).map((found) => ({ ...found, name: nameOf(found.path, root), relative: posix.basename(found.path) }));
  }

  /** A file or folder in the words of `list_files`. */
  describe = ({ path, name, type, size, modified }: FileThere) =>
    ({ name: posix.basename(path), path: name, type: type === 'directory' ? type : 'file', size, modified: modified.toISOString() });

  async info(path: string) {
    const [root, rest] = said(await this.run(`${given(path)}real "$given"\n[ -e "$real" ] || fail missing\nstats; say "$root"\nstat $how "$form" "$real"\n`, [path]), 1);
    const [found] = this.stats(rest, root);
    return { ...this.describe(found), extension: posix.extname(found.path), ran_on: this.placeName };
  }

  /** The files and folders directly in a folder. */
  async list(path: string) {
    const [root, rest] = said(await this.run(`${given(path)}real "$given"
[ -d "$real" ] || fail nofolder
stats; say "$root"
find "$real/." ! -name . -prune \\( -type f -o -type d \\) -exec stat $how "$form" {} + | head -n ${MAX_FOUND} | head -c ${MAX_LISTED}
`, [path]), 1);
    return this.stats(rest, root).sort((a, b) => (a.relative < b.relative ? -1 : 1)).map(this.describe);
  }

  /** The files below a folder, or the file itself, as `walk()` finds them here. */
  async walk(path: string, { folder = false } = {}): Promise<{ files: FileThere[]; one: boolean; cut: boolean }> {
    const skipped = [...SKIPPED].map((name) => `-name ${shellQuote(name)}`).join(' -o ');
    const output = await this.run(`${given(path)}real "$given"
[ ${folder ? '-d' : '-e'} "$real" ] || fail ${folder ? 'nofolder' : 'nopath'}
stats; say "$root"; say "$real"
if [ -f "$real" ]; then echo one; echo .; stat $how "$form" "$real"; exit 0; fi
[ ! -f "$real/.gitignore" ] || base64 < "$real/.gitignore"
echo .
{ find "$real/." -type d \\( ${skipped} \\) -prune -o -type f -exec stat $how "$form" {} + 2>/dev/null || :; } | head -n ${MAX_FOUND} | head -c ${MAX_LISTED}
`, [path]);
    const [root, start, rest] = said(output, 2);
    const mark = /(?:^|\n)\.\n/.exec(rest)!;
    const listed = rest.slice(mark.index + mark[0].length);
    const found = this.stats(listed, root);
    if (rest.startsWith('one\n')) return { files: found, one: true, cut: false };
    const skip = ignoredBy(Buffer.from(rest.slice(0, mark.index), 'base64').toString());
    const folders = new Map<string, boolean>([['.', false]]);
    const hidden = (relative: string): boolean => {
      let known = folders.get(relative);
      if (known === undefined) folders.set(relative, known = hidden(posix.dirname(relative)) || skip(relative, true));
      return known;
    };
    const files = found.map((file) => ({ ...file, relative: posix.relative(start, file.path) }))
      .filter(({ relative }) => !hidden(posix.dirname(relative)) && !skip(relative))
      .sort((a, b) => inWalkOrder(a.relative, b.relative));
    return { files, one: false, cut: found.length >= MAX_FOUND || Buffer.byteLength(listed) >= MAX_LISTED };
  }

  /** The content of `files`, many with one command. With `having`, only of those that have this text. Ends early after 64 MB. */
  async* contents<T extends FileThere>(files: AsyncIterable<T>, having?: string): AsyncGenerator<[file: T, bytes: Buffer]> {
    let batch: T[] = [], size = 0, length = 0, all = 0;
    const get = async () => {
      const output = await this.run(`for file in ${batch.map(({ path }) => shellQuote(path)).join(' ')}; do
${having ? `grep -qF -e ${shellQuote(having)} "$file" 2>/dev/null && ` : ''}base64 < "$file" 2>/dev/null || echo '!'
echo .
done
`);
      const pieces = output.split('.\n');
      const got = batch.flatMap((file, i): Array<[T, Buffer]> => (pieces[i].includes('!') ? [] : [[file, Buffer.from(pieces[i], 'base64')]]));
      batch = [];
      size = length = 0;
      return got;
    };
    for await (const file of files) {
      const { length: name } = shellQuote(file.path);
      if (batch.length > 0 && (size + file.size > FETCHED_BYTES || length + name > SENT / 2)) yield* await get();
      if ((all += file.size) > MAX_SEARCHED) throw new Error('There is too much to search here. Give a narrower path or glob.');
      batch.push(file);
      size += file.size;
      length += name + 1;
    }
    if (batch.length > 0) yield* await get();
  }

  /** Copy or move a file, into `dst` when that is a folder. A copy writes through a link, a move replaces it. */
  async transfer(src: string, dst: string, by: 'copy' | 'move'): Promise<void> {
    const locate = by === 'copy' ? 'real' : 'entry';
    const find = `${given(src)}entry "$given"; source=$real
[ -e "$source" ] || [ -L "$source" ] || fail missing
[ "$source" != "$root" ] || fail root
content=$source
${by === 'copy' ? 'real "$given"; content=$real\n[ -f "$content" ] || fail irregular' : 'if [ -e "$source" ]; then real "$source"; content=$real; fi'}
n=1
${given(dst)}${locate} "$given"; target=$real
if [ -d "$target" ]; then real "$given"; ${locate} "\${real%/}/\${source##*/}"; target=$real; fi
same=$target
if [ -e "$target" ]; then real "$target"; same=$real; fi
if [ "$target" = "$source" ] || [ "$same" = "$content" ]; then fail same; fi
[ ! -d "$target" ] || fail folder
say "$source"; say "$target"
`;
    const act = `mkdir -p -- "\${target%/*}/"\n${by === 'copy' ? 'cp -- "$content" "$target"' : 'mv -f -- "$source" "$target"'}\n`;
    if (this.hasRead) {
      const [source, target] = said(await this.run(find, [src, dst]), 2);
      if (by === 'move') await this.assertUnchangedThere(source);
      await this.assertUnchangedThere(target);
    }
    const output = await this.run(find + act, [src, dst], { change: true });
    for (const path of said(output, 2).slice(by === 'copy' ? 1 : 0, 2)) this.workspace.forget(this.key(path));
  }

  async remove(path: string, { force = false } = {}): Promise<void> {
    if (!force && this.hasRead) await this.assertUnchangedThere((await this.locate(path, 'entry')).path);
    const output = await this.run(`${given(path)}entry "$given"
[ -e "$real" ] || [ -L "$real" ] || fail missing
[ "$real" != "$root" ] || fail root
[ -f "$real" ] || [ -L "$real" ] || fail irregular
rm -f -- "$real"; say "$real"
`, [path], { change: true });
    this.workspace.forget(this.key(said(output, 1)[0]));
  }

  /** What is at `path`, for a comparison or a patch. A file without `bytes` is too large to read, as `problem` says. */
  async look(path: string): Promise<There & { is: '' | 'file' | 'other'; exists: boolean; bytes?: Buffer; problem?: Error }> {
    const there = await this.locate(path);
    const read = there.is !== 'file' ? {} : await this.fetch(there.path).then(({ bytes }) => ({ bytes }), (problem) => {
      if (problem.code !== 'TOO_LARGE') throw problem;
      return { problem: problem as Error };
    });
    return { ...there, exists: there.is !== '', ...read };
  }

  /** For a file that a patch deletes: `take()` it away, or a `copy()` of one that it replaces. Then bring it `back()` or `drop()` it for good. */
  aside(path: string) {
    const find = `${given(path)}entry "$given"\naside=\${real%/*}/.praisonai-${randomUUID()}\n`;
    const { workspace } = this;
    return {
      take: () => this.run(`${find}mv -f -- "$real" "$aside"\n`, [path], { change: true }),
      // It has its name only when it is whole, so that `back()` never brings back a part.
      copy: () => this.run(`${find}cp -p -- "$real" "$aside.part"\nmv -f -- "$aside.part" "$aside"\n`, [path], { change: true }),
      // The patch may have made a folder in its place, which is empty again.
      back: () => this.regardless().run(`${find}rm -f -- "$aside.part"\n[ -e "$aside" ] || exit 0
[ ! -d "$real" ] || find "$real" -depth -type d -exec rmdir -- {} +\nmv -f -- "$aside" "$real"\n`, [path]),
      drop: async () => {
        workspace.forget(this.key(path));
        await this.regardless().run(`${find}rm -f -- "$aside"\n`, [path]);
      },
    };
  }

  /** Run a Python program with `input`, in an empty folder. Undefined when it ran out of time. */
  async python(program: string, input: string, seconds: number): Promise<string | undefined> {
    try {
      return await this.send(Buffer.from(input), {
        name: `tmp=\${TMPDIR:-/tmp}/praisonai-${randomUUID()}/input`,
        // `clean` made the folder when it came first.
        make: `command -v python3 >/dev/null || fail "needs python3"\n(umask 077; mkdir -- "\${tmp%/*}") || { rmdir -- "\${tmp%/*}"; exit 1; }\n: > "$tmp"`,
        end: `cd -- "\${tmp%/*}"
printf %s '${Buffer.from(program).toString('base64')}' | base64 -d > program.py
sh -c 'echo $$ > pid && [ ! -e stop ] && exec python3 -I program.py < input' &
status=0; wait $! || status=$?
cd / && rm -rf -- "\${tmp%/*}"
exit $status`,
        // Ends a program that nobody waits for any more. One that has not begun sees the folder or `stop`, and then cleans up itself.
        clean: `[ -z "$late" ] || ! mkdir -- "\${tmp%/*}" 2>/dev/null || exit 0
cd -- "\${tmp%/*}" 2>/dev/null || exit 0
: > stop
if [ -s pid ]; then kill -9 "$(cat pid)" 2>/dev/null || :; elif [ -n "$late" ]; then exit 0; fi
cd / && rm -rf -- "\${tmp%/*}"`,
      }, [], { seconds: Math.ceil(seconds) });
    } catch (error) {
      if ((error as { code?: string }).code === 'TIMEOUT') return undefined;
      throw error;
    }
  }
}

const placeIds = new WeakMap<object, string>();

/** The last change in each place. Two changes at once, each of several commands, could undo one another. */
const changes = new WeakMap<object, Promise<unknown>>();

/** `tool`, which also knows how to do its work in the place of `toolsRunOn`. With `alone` it waits for earlier changes there. */
export function alsoOnPlace<T extends FunctionTool, A = Parameters<T['execute']>[0]>(
  workspace: Workspace, tool: T, run: (folder: FolderOnPlace, args: A) => unknown, alone = false,
): T & { runOnPlace: RunOnPlace } {
  const runOnPlace: RunOnPlace = async (given, execute, placeName, context) => {
    const args = await checkArguments(tool.parameters, given, tool.name) as A;
    const start = async () => run(new FolderOnPlace(workspace, execute, placeName, context), args);
    if (!alone) return start();
    const change = (changes.get(execute) ?? Promise.resolve()).then(start);
    changes.set(execute, change.catch(() => undefined));
    return change;
  };
  return Object.assign(tool, { runOnPlace });
}

/**
 * The text of a file, a web page or a folder: the one place where `Knowledge`,
 * an Agent's `knowledge` option and the `knowledge` command read their sources.
 * Node only. Node's modules are loaded on first use, because a web app that
 * holds the Agent must still be built.
 */
import { isSecretFile } from '../tools/local/secret-files';
import type { UnpackBudget } from './office';
import { HTMLReader, OfficeReader, PDFReader } from './readers';

const MEDIA = ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'tiff', 'webp', 'ico', 'mp3', 'wav', 'ogg', 'm4a', 'mp4', 'mov', 'webm'];
const OLD_OFFICE = ['doc', 'xls', 'ppt'];
const OFFICE = new OfficeReader().extensions;

/** Lower-case extension without the dot; '' when there is none. */
export function extensionOf(file: string): string {
  return /[^./\\]\.([^./\\]+)$/.exec(file)?.[1].toLowerCase() ?? '';
}

/** True for pictures, sound and video: there is no text to read in them. */
export function isMediaFile(file: string): boolean {
  return MEDIA.includes(extensionOf(file));
}

/** Decode text in the encoding it says it has: `charset`, a byte order mark, UTF-8, or else that of old Windows files. */
function decodeText(data: Buffer, source: string, charset?: string): string {
  const mark = data[0] === 0xff && data[1] === 0xfe ? 'utf-16le' : data[0] === 0xfe && data[1] === 0xff ? 'utf-16be' : undefined;
  if (!mark && !charset && data.subarray(0, 8192).includes(0)) throw new Error(`${source} is not a text file`);
  for (const encoding of [mark ?? charset, 'utf-8']) {
    if (!encoding) continue;
    try {
      return new TextDecoder(encoding, { fatal: encoding === 'utf-8' }).decode(data);
    } catch {
      // An unknown encoding, or not UTF-8
    }
  }
  return new TextDecoder('windows-1252').decode(data);
}

async function textOf(data: Buffer, extension: string, source: string, charset?: string, budget?: UnpackBudget): Promise<string> {
  if (extension === 'pdf') return (await new PDFReader().parseBuffer(data, source)).content;
  if (OFFICE.includes(extension)) return (await import('./office')).officeText(data, extension, source, budget);
  if (extension === 'zip') return zipText(data, source);
  if (MEDIA.includes(extension)) throw new Error(`Pictures, sound and video have no text to read: ${source}`);
  if (OLD_OFFICE.includes(extension)) {
    throw new Error(`Files of Office 2003 and older cannot be read. Save ${source} as .${extension}x`);
  }
  const text = decodeText(data, source, charset);
  return extension === 'html' || extension === 'htm' ? new HTMLReader().parse(text, source).content : text;
}

/** Every file in the archive that has text, each under its name. */
async function zipText(data: Buffer, source: string): Promise<string> {
  const { ZipFile } = await import('./office');
  const zip = new ZipFile(data, source);
  const texts: string[] = [];
  for (const name of zip.names()) {
    const extension = extensionOf(name);
    if (extension === 'zip' || isMediaFile(name) || name.startsWith('__MACOSX/')) continue;
    if (isSecretFile(name)) {
      console.warn(`Skipped in ${source}: ${name} can hold keys or passwords`);
      continue;
    }
    const part = (await zip.read(name))!;
    try {
      const text = (await textOf(part, extension, `${source}/${name}`, undefined, zip.budget)).trim();
      if (text) texts.push(`## File: ${name}\n\n${text}`);
    } catch (error) {
      console.warn(`Skipped in ${source}: ${(error as Error).message}`);
    }
  }
  return texts.join('\n\n');
}

/** The text of a local file. Throws when it has none that can be read. */
export async function readFileText(file: string): Promise<string> {
  const fs = await import('fs');
  return textOf(await fs.promises.readFile(file), extensionOf(file), file);
}

const TYPES: Array<[RegExp, string]> = [
  [/html/, 'html'],
  [/pdf/, 'pdf'],
  [/wordprocessingml/, 'docx'],
  [/spreadsheetml/, 'xlsx'],
  [/presentationml/, 'pptx'],
  [/^application\/(?:x-)?zip/, 'zip'],
  [/^image\/(?!svg)/, 'png'],
  [/^(?:audio|video)\//, 'mp4'],
  [/^text\/|json|xml/, 'txt'],
];

/** Most bytes to take from a web address, also after unpacking. */
const MAX_DOWNLOAD = 100 * 1024 * 1024;

/** The text of a web address. Private and internal addresses are refused, see `utils/url-safety`. */
export async function readUrlText(url: string): Promise<string> {
  const { safeFetch } = await import('../utils/url-safety');
  const { status, contentType, body } = await safeFetch(url, { maxBytes: MAX_DOWNLOAD });
  if (status < 200 || status >= 300) throw new Error(`No content could be extracted from URL: ${url} (HTTP ${status})`);
  const type = contentType.toLowerCase();
  let extension = TYPES.find(([pattern]) => pattern.test(type.split(';')[0]))?.[1] ?? extensionOf(new URL(url).pathname);
  const start = body.toString('latin1', 0, 1024);
  if (!type && /^\s*<(?:!doctype html|html)/i.test(start)) extension = 'html';
  const charset = /charset=["']?([\w-]+)/.exec(type)?.[1]
    ?? (extension === 'html' ? /<meta[^>]+charset=["']?([\w-]+)/i.exec(start)?.[1] : undefined);
  const text = (await textOf(body, extension, url, charset)).trim();
  if (!text) throw new Error(`No content could be extracted from URL: ${url}`);
  return text;
}

/** Every file below `root`. A link to a file outside of it, and a file of keys or passwords, is left out with a warning. `skipDependencies` leaves out `node_modules`. */
export async function listFiles(
  root: string, options: { skipHiddenDirs?: boolean; skipDependencies?: boolean } = {},
): Promise<string[]> {
  const fs = await import('fs');
  const path = await import('path');
  const files: string[] = [];
  const secret: string[] = [];
  const inside = (file: string) => {
    if (!fs.statSync(file, { throwIfNoEntry: false })?.isFile()) return false;
    const way = path.relative(fs.realpathSync(root), fs.realpathSync(file));
    const out = way === '..' || way.startsWith(`..${path.sep}`) || path.isAbsolute(way);
    if (out) console.warn(`Skipped ${file}: it is a link to a file outside of ${root}`);
    return !out;
  };
  const walk = (folder: string) => {
    let entries: import('fs').Dirent[];
    try {
      entries = fs.readdirSync(folder, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      const full = path.join(folder, entry.name);
      if (entry.isDirectory()) {
        if (options.skipHiddenDirs && entry.name.startsWith('.')) continue;
        if (options.skipDependencies && entry.name === 'node_modules') continue;
        walk(full);
      } else if (entry.isFile() || (entry.isSymbolicLink() && inside(full))) {
        if (isSecretFile(full) || (entry.isSymbolicLink() && isSecretFile(fs.realpathSync(full)))) secret.push(full);
        else files.push(full);
      }
    }
  };
  walk(root);
  if (secret.length > 0) {
    console.warn(
      `Skipped ${secret[0]}${secret.length > 1 ? ` and ${secret.length - 1} more` : ''}: such files can hold keys or passwords. To use one, give its own path.`,
    );
  }
  return files;
}

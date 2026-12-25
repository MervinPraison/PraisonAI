/**
 * The text of Word, Excel and PowerPoint files and of ZIP archives, without a package.
 *
 * All of them are ZIP files that hold XML. The text comes out as Markdown like
 * Python's MarkItDown writes it: headings, lists and tables. Imported on first
 * use, Node only.
 */
import { nodeBuiltin } from '../utils/node-builtin';

/** Most bytes one file may unpack to, so that a small file cannot fill the memory. */
const MAX_UNPACKED = 256 * 1024 * 1024;

/** What is left of that limit. An archive shares it with the files inside. */
export interface UnpackBudget { left: number }

export const OFFICE_EXTENSIONS = ['docx', 'docm', 'xlsx', 'xlsm', 'pptx', 'pptm'];

async function inflate(packed: Buffer, maxOutputLength: number): Promise<Buffer> {
  const zlib = await nodeBuiltin('zlib');
  return new Promise((resolve, reject) =>
    zlib.inflateRaw(packed, { maxOutputLength }, (error, data) => (error ? reject(error) : resolve(data))));
}

// ---------------------------------------------------------------- ZIP

/** The files of a ZIP archive. A part is unpacked when it is read. */
export class ZipFile {
  private readonly entries = new Map<string, { method: number; flags: number; size: number; at: number }>();

  constructor(private readonly data: Buffer, readonly source: string, readonly budget: UnpackBudget = { left: MAX_UNPACKED }) {
    // The directory of the archive is at its end, before a comment of up to 64 KB.
    let end = data.length - 22;
    const first = Math.max(0, end - 0xffff);
    while (end >= first && data.readUInt32LE(end) !== 0x06054b50) end--;
    if (end < first) throw new Error(`${source} is damaged, or not the kind of file its name says`);
    const count = data.readUInt16LE(end + 10);
    let at = data.readUInt32LE(end + 16);
    for (let i = 0; i < count; i++) {
      if (at + 46 > data.length || data.readUInt32LE(at) !== 0x02014b50) {
        throw new Error(`${source} is damaged, or too large a ZIP file to read`);
      }
      const nameEnd = at + 46 + data.readUInt16LE(at + 28);
      this.entries.set(data.toString('utf-8', at + 46, nameEnd).replace(/\\/g, '/'), {
        flags: data.readUInt16LE(at + 8),
        method: data.readUInt16LE(at + 10),
        size: data.readUInt32LE(at + 20),
        at: data.readUInt32LE(at + 42),
      });
      at = nameEnd + data.readUInt16LE(at + 30) + data.readUInt16LE(at + 32);
    }
  }

  names(): string[] {
    return [...this.entries.keys()].filter((name) => !name.endsWith('/'));
  }

  /** The bytes of one part; undefined when the archive has no such part. */
  async read(name: string): Promise<Buffer | undefined> {
    const entry = this.entries.get(name);
    if (!entry) return undefined;
    if (entry.flags & 1) throw new Error(`${this.source} is protected with a password`);
    if (entry.at + 30 > this.data.length) throw new Error(`${this.source} is damaged`);
    const start = entry.at + 30 + this.data.readUInt16LE(entry.at + 26) + this.data.readUInt16LE(entry.at + 28);
    const packed = this.data.subarray(start, start + entry.size);
    if (entry.method !== 0 && entry.method !== 8) throw new Error(`${this.source} is packed in a way that cannot be read`);
    let data = packed;
    if (entry.method === 8) {
      try {
        data = await inflate(packed, Math.max(this.budget.left, 1));
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ERR_BUFFER_TOO_LARGE') this.take(Infinity);
        throw new Error(`${this.source} is damaged: ${(error as Error).message}`);
      }
    }
    this.take(data.length);
    return data;
  }

  /** Count `size` more bytes or characters: a text may also be used many times. */
  take(size: number): void {
    this.budget.left -= size;
    if (this.budget.left < 0) throw new Error(`${this.source} unpacks to more than 256 MB`);
  }

  async text(name: string): Promise<string> {
    const data = await this.read(name);
    if (!data) return '';
    const utf16 = data[0] === 0xff && data[1] === 0xfe;
    return new TextDecoder(utf16 ? 'utf-16le' : 'utf-8').decode(data);
  }
}

// ---------------------------------------------------------------- XML

type Attributes = Record<string, string>;

interface XmlVisitor {
  open(name: string, attributes: Attributes): void;
  close?(name: string): void;
  text?(text: string): void;
}

const ENTITIES: Record<string, string> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" };

function unescapeXml(text: string): string {
  if (!text.includes('&')) return text;
  return text.replace(/&(?:#x([0-9a-f]{1,6})|#(\d{1,7})|(\w{2,4}));/gi, (whole, hex, decimal, name) => {
    if (name) return ENTITIES[name] ?? whole;
    const code = hex ? parseInt(hex, 16) : Number(decimal);
    return code <= 0x10ffff ? String.fromCodePoint(code) : whole;
  });
}

/** Where the tag that starts at `from` ends; -1 when it does not. A quoted value may hold a `>`. */
function tagEnd(xml: string, from: number): number {
  const stop = /[>"']/g;
  stop.lastIndex = from;
  for (let found = stop.exec(xml); found; found = stop.exec(xml)) {
    if (found[0] === '>') return found.index;
    const close = xml.indexOf(found[0], stop.lastIndex);
    if (close < 0) return -1;
    stop.lastIndex = close + 1;
  }
  return -1;
}

/**
 * Go through a document. Names come without their prefix: `w:p` and `a:p` are
 * `p`. Only `r:id` keeps it, because a slide also has an `id` of its own.
 */
function walkXml(xml: string, visitor: XmlVisitor): void {
  let at = 0;
  while (at < xml.length) {
    if (xml[at] !== '<') {
      const next = xml.indexOf('<', at);
      visitor.text?.(unescapeXml(xml.slice(at, next < 0 ? undefined : next)));
      if (next < 0) return;
      at = next;
    }
    const cdata = xml.startsWith('<![CDATA[', at);
    if (cdata || xml.startsWith('<!--', at)) {
      const end = xml.indexOf(cdata ? ']]>' : '-->', at);
      if (end < 0) return;
      if (cdata) visitor.text?.(xml.slice(at + 9, end));
      at = end + 3;
      continue;
    }
    const end = tagEnd(xml, at);
    if (end < 0) return;
    const tag = xml.slice(at + 1, end);
    at = end + 1;
    const name = /^\/?(?:[\w.-]+:)?([\w.-]+)/.exec(tag)?.[1];
    if (!name) continue;
    if (tag[0] === '/') { visitor.close?.(name); continue; }
    const attributes: Attributes = {};
    for (const [, key, double, single] of tag.matchAll(/([\w.:-]{1,64})\s{0,8}=\s{0,8}(?:"([^"]*)"|'([^']*)')/g)) {
      attributes[key === 'r:id' ? key : key.slice(key.indexOf(':') + 1)] = unescapeXml(double ?? single);
    }
    visitor.open(name, attributes);
    if (tag.endsWith('/')) visitor.close?.(name);
  }
}

interface Relation { id: string; type: string; target: string }

/** The parts that `part` refers to ('' for the archive itself). */
async function relationsOf(zip: ZipFile, part: string): Promise<Relation[]> {
  const slash = part.lastIndexOf('/') + 1;
  const relations: Relation[] = [];
  walkXml(await zip.text(`${part.slice(0, slash)}_rels/${part.slice(slash)}.rels`), {
    open(name, a) {
      if (name !== 'Relationship' || a.TargetMode === 'External' || !a.Target) return;
      // The address of the part, from the folder of this one: "../notesSlides/notesSlide1.xml"
      const target = decodeURI(new URL(a.Target, `file:///${part}`).pathname).slice(1);
      relations.push({ id: a.Id, type: (a.Type ?? '').split('/').pop()!, target });
    },
  });
  return relations;
}

const targetsById = (relations: Relation[]) => new Map(relations.map(({ id, target }) => [id, target]));

// ---------------------------------------------------------------- Text with headings, lists and tables

const cellText = (text: string) => text.replace(/\s+/g, ' ').trim().replace(/\|/g, '\\|');
const tableRow = (cells: string[]) => `| ${cells.map(cellText).join(' | ')} |`;

function tableText(rows: string[][]): string {
  if (rows.length === 0) return '';
  return [tableRow(rows[0]), `|${' --- |'.repeat(rows[0].length)}`, ...rows.slice(1).map(tableRow)].join('\n');
}

/** Old versions of a text, and the copy of a text box for old programs. */
const SKIPPED = new Set(['Fallback', 'moveFrom', 'del', 'pPrChange', 'rPrChange']);
/** Slide number, date and footer of a slide, and the picture of a slide in its notes. */
const SLIDE_FURNITURE = new Set(['sldNum', 'dt', 'ftr', 'hdr', 'sldImg']);

/** What a paragraph style stands for: a heading of this level, or an item of a list. */
type Style = { level: number; item: boolean };

/** Paragraphs and tables of a Word document, a slide or its notes. */
function blocksOf(xml: string, styles: Map<string, Style> = new Map()): string {
  const root: string[] = [];
  const tables: Array<{ rows: string[][]; cell: string[] }> = [];
  const paragraphs: Array<Style & { text: string }> = [];
  let skipped = 0;
  let inProperties = 0;
  let inText = 0;
  let placeholder = '';
  const sink = () => tables[tables.length - 1]?.cell ?? root;

  walkXml(xml, {
    open(name, a) {
      if (SKIPPED.has(name)) skipped++;
      if (skipped) return;
      const paragraph = paragraphs[paragraphs.length - 1];
      if (name === 'p') paragraphs.push({ text: '', level: 0, item: false });
      else if (name === 'pPr') inProperties++;
      else if (name === 't') inText++;
      else if (name === 'tbl') tables.push({ rows: [], cell: [] });
      else if (name === 'tr' && tables.length) tables[tables.length - 1].rows.push([]);
      else if (name === 'tc' && tables.length) tables[tables.length - 1].cell = [];
      else if (name === 'sp') placeholder = '';
      else if (name === 'ph') placeholder = a.type ?? 'body';
      else if (paragraph && name === 'pStyle') Object.assign(paragraph, styles.get(a.val));
      else if (paragraph && name === 'numPr') paragraph.item = true;
      else if (paragraph && !inProperties && name === 'tab') paragraph.text += '\t';
      else if (paragraph && (name === 'br' || name === 'cr')) paragraph.text += '\n';
      else if (paragraph && name === 'noBreakHyphen') paragraph.text += '-';
    },
    close(name) {
      if (SKIPPED.has(name)) { skipped = Math.max(0, skipped - 1); return; }
      if (skipped) return;
      if (name === 'pPr') inProperties = Math.max(0, inProperties - 1);
      else if (name === 't') inText = Math.max(0, inText - 1);
      else if (name === 'tc' && tables.length) {
        const table = tables[tables.length - 1];
        table.rows[table.rows.length - 1]?.push(table.cell.join(' '));
        table.cell = [];
      } else if (name === 'tbl' && tables.length) {
        const text = tableText(tables.pop()!.rows.filter((row) => row.length > 0));
        if (text) sink().push(text);
      } else if (name === 'p') {
        const paragraph = paragraphs.pop();
        const text = paragraph?.text.trim();
        if (!paragraph || !text || SLIDE_FURNITURE.has(placeholder)) return;
        const level = placeholder === 'title' || placeholder === 'ctrTitle' ? 1 : paragraph.level;
        sink().push(level ? `${'#'.repeat(level)} ${text}` : paragraph.item ? `- ${text}` : text);
      }
    },
    text(text) {
      if (inText && !skipped && paragraphs.length) paragraphs[paragraphs.length - 1].text += text;
    },
  });
  return root.reduce((all, block, i) =>
    all + (i === 0 ? '' : block.startsWith('- ') && root[i - 1].startsWith('- ') ? '\n' : '\n\n') + block, '');
}

// ---------------------------------------------------------------- Word

async function wordText(zip: ZipFile, main: string): Promise<string> {
  const styles = new Map<string, Style>();
  const relations = await relationsOf(zip, main);
  const part = (type: string) => relations.find((r) => r.type === type)?.target ?? '';
  let style: Style | undefined;
  walkXml(await zip.text(part('styles')), {
    open(name, a) {
      if (name === 'style') styles.set(a.styleId ?? '', style = { level: 0, item: false });
      if (!style) return;
      if (name === 'numPr') style.item = true;
      // The id is in the language of the author's Word, the name is always English.
      const level = name === 'name' ? /^(?:heading ([1-6])|(title))$/i.exec(a.val ?? '') : null;
      if (level) style.level = level[2] ? 1 : Number(level[1]);
    },
  });
  const parts = [main, part('footnotes'), part('endnotes')].filter(Boolean);
  const texts: string[] = [];
  for (const name of parts) texts.push(blocksOf(await zip.text(name), styles));
  return texts.filter(Boolean).join('\n\n');
}

// ---------------------------------------------------------------- PowerPoint

async function slidesText(zip: ZipFile, main: string): Promise<string> {
  const targets = targetsById(await relationsOf(zip, main));
  const slides: string[] = [];
  walkXml(await zip.text(main), {
    open(name, a) {
      if (name === 'sldId') slides.push(targets.get(a['r:id']) ?? '');
    },
  });
  const texts: string[] = [];
  for (const [i, slide] of slides.entries()) {
    if (!slide) continue;
    const notes = (await relationsOf(zip, slide)).find((r) => r.type === 'notesSlide');
    const noteText = notes ? blocksOf(await zip.text(notes.target)) : '';
    const text = [blocksOf(await zip.text(slide)), noteText && `### Notes:\n${noteText}`].filter(Boolean).join('\n\n');
    if (text) texts.push(`<!-- Slide number: ${i + 1} -->\n${text}`);
  }
  return texts.join('\n\n');
}

// ---------------------------------------------------------------- Excel

/** Is this number format one for dates or times? */
function isDateFormat(code: string): boolean {
  // Excel takes no more than 255 characters.
  return /[ymdhs]/i.test(code.slice(0, 1000).replace(/"[^"]*"|\\.|_.|\*.|\[(?!h+\]|m+\]|s+\])[^\]]*\]/gi, '').replace(/general/gi, ''));
}
const isBuiltInDate = (id: number) => (id >= 14 && id <= 22) || (id >= 27 && id <= 36) || (id >= 45 && id <= 47) || (id >= 50 && id <= 58);

/** Excel counts days from the end of 1899, or from 1904 in files from old Macs. */
function dateText(serial: number, from1904: boolean): string | undefined {
  const date = new Date(Math.round((serial + (from1904 ? 1462 : 0) - 25569) * 86400) * 1000);
  if (Number.isNaN(date.getTime())) return undefined;
  const [day, time] = date.toISOString().slice(0, 19).split('T');
  if (serial < 1) return time;
  return time === '00:00:00' ? day : `${day} ${time}`;
}

const MAX_COLUMNS = 16384;
/** Most cells to read, empty ones between others included. */
const MAX_CELLS = 10_000_000;

function columnOf(reference: string | undefined): number | undefined {
  const letters = /^[A-Z]{1,3}(?=\d)/.exec(reference ?? '')?.[0];
  if (!letters) return undefined;
  const column = [...letters].reduce((n, letter) => n * 26 + letter.charCodeAt(0) - 64, 0) - 1;
  return column < MAX_COLUMNS ? column : undefined;
}

async function sheetsText(zip: ZipFile, main: string): Promise<string> {
  const relations = await relationsOf(zip, main);
  const targets = targetsById(relations);
  const part = (type: string) => relations.find((r) => r.type === type)?.target ?? '';

  const sheets: Array<{ name: string; target: string }> = [];
  let from1904 = false;
  walkXml(await zip.text(main), {
    open(name, a) {
      if (name === 'workbookPr') from1904 = a.date1904 === '1' || a.date1904 === 'true';
      if (name === 'sheet') sheets.push({ name: a.name ?? '', target: targets.get(a['r:id']) ?? '' });
    },
  });

  const strings: string[] = [];
  let inText = false;
  let phonetic = 0; // the reading of a Japanese text, not a part of it
  walkXml(await zip.text(part('sharedStrings')), {
    open(name) {
      if (name === 'si') strings.push('');
      else if (name === 't') inText = true;
      else if (name === 'rPh') phonetic++;
    },
    close(name) {
      if (name === 't') inText = false;
      else if (name === 'rPh') phonetic--;
    },
    text(text) { if (inText && !phonetic && strings.length) strings[strings.length - 1] += text; },
  });

  const formats = new Map<number, string>();
  const dateStyles: boolean[] = [];
  let inCellFormats = false;
  walkXml(await zip.text(part('styles')), {
    open(name, a) {
      if (name === 'numFmt') formats.set(Number(a.numFmtId), a.formatCode ?? '');
      else if (name === 'cellXfs') inCellFormats = true;
      else if (name === 'xf' && inCellFormats) {
        const id = Number(a.numFmtId ?? 0);
        dateStyles.push(formats.has(id) ? isDateFormat(formats.get(id)!) : isBuiltInDate(id));
      }
    },
    close(name) { if (name === 'cellXfs') inCellFormats = false; },
  });

  const valueOf = (value: string, type: string | undefined, style: number): string => {
    if (type === 's') return strings[Number(value)] ?? '';
    if (type === 'b') return value === '1' ? 'TRUE' : 'FALSE';
    if ((type !== undefined && type !== 'n') || value.trim() === '' || Number.isNaN(Number(value))) return value;
    const number = Number(value);
    // A file holds 0.1 + 0.2 as 0.30000000000000004. Excel shows 15 digits.
    return (dateStyles[style] ? dateText(number, from1904) : undefined) ?? String(Number(number.toPrecision(15)));
  };

  const texts: string[] = [];
  let cells = 0;
  for (const sheet of sheets) {
    const rows: string[][] = [];
    let row: string[] = [];
    let cell: { column: number; type?: string; style: number; value: string } | undefined;
    let inValue = false;
    walkXml(await zip.text(sheet.target), {
      open(name, a) {
        if (name === 'row') row = [];
        else if (name === 'c') cell = { column: columnOf(a.r) ?? row.length, type: a.t, style: Number(a.s ?? 0), value: '' };
        else if (name === 'v' || name === 't') inValue = true;
      },
      close(name) {
        if (name === 'v' || name === 't') inValue = false;
        else if (name === 'c' && cell) {
          const value = valueOf(cell.value, cell.type, cell.style);
          if (cell.type === 's') zip.take(value.length); // One text of the file can stand in every cell.
          if (value !== '' && cell.column < MAX_COLUMNS) {
            while (row.length < cell.column) row.push('');
            row[cell.column] = value;
          }
          cell = undefined;
        } else if (name === 'row' && row.length > 0) {
          rows.push(row);
          cells += row.length;
          if (cells > MAX_CELLS) throw new Error(`${zip.source} has more than ${MAX_CELLS} cells`);
        }
      },
      text(text) { if (inValue && cell) cell.value += text; },
    });
    if (rows.length > 0) texts.push(`## ${sheet.name}\n${tableText(rows)}`);
  }
  return texts.join('\n\n');
}

// ---------------------------------------------------------------- Entry point

/** The text of a .docx, .xlsx or .pptx file (or their macro forms) as Markdown. */
export async function officeText(data: Buffer, extension: string, source: string, budget?: UnpackBudget): Promise<string> {
  if (data.length > 4 && data.readUInt32BE(0) === 0xd0cf11e0) {
    throw new Error(`${source} is protected with a password, or in the format of Office 2003 and older. ` +
      `Save it without a password as .${extension.slice(0, 3)}x`);
  }
  const zip = new ZipFile(data, source, budget);
  const main = (await relationsOf(zip, '')).find((r) => r.type === 'officeDocument')?.target;
  if (!main) throw new Error(`${source} is damaged, or not the kind of file its name says`);
  if (extension.startsWith('doc')) return wordText(zip, main);
  if (extension.startsWith('ppt')) return slidesText(zip, main);
  return sheetsText(zip, main);
}

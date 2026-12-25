/**
 * Document Readers - Parse various document formats
 * 
 * Provides readers for text, markdown, PDF, HTML, Word, Excel, PowerPoint and code files.
 * The parsers for PDF and Office files are loaded on first use.
 * 
 * @example
 * ```typescript
 * import { TextReader, MarkdownReader, createReader } from 'praisonai';
 * 
 * const reader = createReader('markdown');
 * const content = await reader.read('docs/guide.md');
 * ```
 */

import { optionalImport } from '../utils/optional-import';
import { randomUUID } from '../utils/uuid';

/**
 * Parsed document result
 */
export interface ParsedDocument {
    /** Document ID */
    id: string;
    /** Document title/name */
    title: string;
    /** Plain text content */
    content: string;
    /** Original format */
    format: string;
    /** Document metadata */
    metadata: {
        source: string;
        size: number;
        pageCount?: number;
        wordCount: number;
        charCount: number;
        headers?: string[];
        links?: string[];
    };
    /** Sections/chunks */
    sections?: Array<{ title?: string; content: string; level?: number }>;
}

/**
 * Reader interface
 */
export interface Reader {
    /** Supported file extensions */
    extensions: string[];
    /** Read from file path */
    read(path: string): Promise<ParsedDocument>;
    /** Parse content directly */
    parse(content: string, source?: string): ParsedDocument;
}

/**
 * TextReader - Plain text files
 */
export class TextReader implements Reader {
    extensions = ['txt', 'text'];

    async read(path: string): Promise<ParsedDocument> {
        // Lazy load fs
        const fs = await import('fs').then(m => m.promises).catch(() => null);
        if (!fs) throw new Error('File system not available');

        const content = await fs.readFile(path, 'utf-8');
        return this.parse(content, path);
    }

    parse(content: string, source?: string): ParsedDocument {
        const lines = content.split('\n');
        const title = source?.split('/').pop() ?? 'Untitled';

        return {
            id: randomUUID(),
            title,
            content,
            format: 'text',
            metadata: {
                source: source ?? 'unknown',
                size: content.length,
                wordCount: content.split(/\s+/).filter(Boolean).length,
                charCount: content.length,
            },
            sections: [{ content }],
        };
    }
}

/**
 * Mark the lines that belong to fenced code blocks (``` or ~~~), also inside lists
 * and blockquotes. A block ends at a fence at least as long as its opening one, or
 * with its blockquote. Without either it runs to the end of the document, unless it
 * is indented: that may be literal backticks in an indented code block.
 * `codeText` holds the code lines without the fences and the quote markers.
 */
function findFencedCode(lines: string[]): { isCode: boolean[]; codeText: Map<number, string> } {
    const quoteDepth = (prefix: string) => prefix.split('>').length - 1;
    const isCode = lines.map(() => false);
    const codeText = new Map<number, string>();
    const unclosed = new Set<string>(); // Do not search the whole document again for these

    for (let start = 0; start < lines.length; start++) {
        const open = lines[start].match(/^((?:[ \t>]|[-*+][ \t]|\d+[.)][ \t])*)(`{3,}(?=[^`]*$)|~{3,})/);
        if (!open) continue;
        const [, prefix, fence] = open;
        const depth = quoteDepth(prefix);
        // A quote marker may take one space of its own before the usual three of indentation
        const literal = !/^(?: {0,3}>(?: {0,4}>)* {0,4}| {0,3})$/.test(prefix);

        if (literal && unclosed.has(depth + fence)) continue;

        let end = start + 1;
        let closed = false;
        for (; end < lines.length && !closed; end++) {
            const [, inner, text] = lines[end].match(/^([ \t>]*)(.*)/)!;
            if (quoteDepth(inner) < depth) break;
            const run = text.trimEnd();
            // A fence opened at the root cannot close on an indented code line.
            const closingIndentFits = prefix !== '' || /^ {0,3}$/.test(inner);
            closed = closingIndentFits && quoteDepth(inner) === depth
                && run.length >= fence.length && run === fence[0].repeat(run.length);
        }
        if (!closed && literal) {
            if (end === lines.length) unclosed.add(depth + fence);
            continue;
        }
        isCode.fill(true, start, end);
        const quote = new RegExp(`^(?:[ \\t]*> ?){${depth}}`);
        for (let index = start + 1; index < (closed ? end - 1 : end); index++) {
            codeText.set(index, lines[index].replace(quote, ''));
        }
        start = end - 1;
    }
    return { isCode, codeText };
}

interface MarkdownLink { start: number; end: number; text: string; target: string }

/** What `/\[([^\]]+)\]\(([^)]+)\)/g` finds, in one pass also when many brackets are left open. */
function findLinks(content: string): MarkdownLink[] {
    const links: MarkdownLink[] = [];
    let start = content.indexOf('[');
    while (start >= 0) {
        const close = content.indexOf(']', start + 1);
        if (close < 0) break;
        let next = close + 1; // No bracket before `close` can do better than this one
        if (close > start + 1 && content[close + 1] === '(') {
            const end = content.indexOf(')', close + 2);
            if (end < 0) break;
            if (end > close + 2) {
                links.push({ start, end: end + 1, text: content.slice(start + 1, close), target: content.slice(close + 2, end) });
                next = end + 1;
            }
        }
        start = content.indexOf('[', next);
    }
    return links;
}

/** Leave the text of each link. */
function withoutLinks(content: string): string {
    let kept = '';
    let from = 0;
    for (const { start, end, text } of findLinks(content)) {
        kept += content.slice(from, start) + text;
        from = end;
    }
    return kept + content.slice(from);
}

/**
 * MarkdownReader - Markdown files
 */
export class MarkdownReader implements Reader {
    extensions = ['md', 'markdown', 'mdx'];

    async read(path: string): Promise<ParsedDocument> {
        const fs = await import('fs').then(m => m.promises).catch(() => null);
        if (!fs) throw new Error('File system not available');

        const content = await fs.readFile(path, 'utf-8');
        return this.parse(content, path);
    }

    parse(content: string, source?: string): ParsedDocument {
        content = content.replace(/^\uFEFF/, ''); // A byte order mark would hide a first-line fence or title
        const lines = content.split('\n');
        const { isCode, codeText } = findFencedCode(lines);
        const prose = lines.filter((_, index) => !isCode[index]).join('\n');
        const title = this.extractTitle(prose) ?? source?.split('/').pop() ?? 'Untitled';
        const headers = this.extractHeaders(prose);
        const links = this.extractLinks(prose);
        const sections = this.extractSections(lines, isCode);
        const plainText = this.extractPlainText(lines, isCode, codeText);

        return {
            id: randomUUID(),
            title,
            content: plainText,
            format: 'markdown',
            metadata: {
                source: source ?? 'unknown',
                size: content.length,
                wordCount: plainText.split(/\s+/).filter(Boolean).length,
                charCount: plainText.length,
                headers,
                links,
            },
            sections,
        };
    }

    private extractTitle(content: string): string | undefined {
        const match = content.match(/^#\s+(.+)$/m);
        return match?.[1];
    }

    private extractHeaders(content: string): string[] {
        const matches = content.matchAll(/^(#{1,6})\s+(.+)$/gm);
        return Array.from(matches).map(m => m[2]);
    }

    private extractLinks(content: string): string[] {
        return findLinks(content).map((link) => link.target);
    }

    private extractSections(lines: string[], isCode: boolean[]): Array<{ title?: string; content: string; level?: number }> {
        const sections: Array<{ title?: string; content: string; level?: number }> = [];
        let currentSection: { title?: string; content: string; level?: number } = { content: '' };

        for (const [index, line] of lines.entries()) {
            const headerMatch = !isCode[index] && line.match(/^(#{1,6})\s+(.+)\r?$/);
            if (headerMatch) {
                if (currentSection.content.trim()) {
                    sections.push({ ...currentSection, content: currentSection.content.trim() });
                }
                currentSection = {
                    title: headerMatch[2],
                    content: '',
                    level: headerMatch[1].length,
                };
            } else {
                currentSection.content += line + '\n';
            }
        }

        if (currentSection.content.trim()) {
            sections.push({ ...currentSection, content: currentSection.content.trim() });
        }

        return sections;
    }

    /** Strip Markdown from the prose and keep the text of code blocks as written. */
    private extractPlainText(lines: string[], isCode: boolean[], codeText: Map<number, string>): string {
        const text: string[] = [];
        let from = 0;
        for (let index = 0; index <= lines.length; index++) {
            if (index < lines.length && !isCode[index]) continue;
            if (index > from) {
                let prose = this.stripMarkdown(lines.slice(from, index).join('\n'));
                if (!text.length) prose = prose.trimStart();
                if (index === lines.length) prose = prose.trimEnd();
                // Code at either end of the document keeps its white space
                if (prose || (text.length && index < lines.length)) text.push(prose);
            }
            const code = codeText.get(index);
            if (code !== undefined) text.push(code);
            from = index + 1;
        }
        return text.join('\n').replace(/\r$/, '');
    }

    private stripMarkdown(content: string): string {
        const text = content
            .replace(/^#{1,6}\s+/gm, '') // Headers
            .replace(/\*\*(.+?)\*\*/g, '$1') // Bold
            .replace(/\*(.+?)\*/g, '$1') // Italic
            .replace(/`(.+?)`/g, '$1'); // Inline code
        return withoutLinks(text)
            // The white space is taken once, with or without what follows it: many empty lines must not be read again for each of them.
            // `^` also matches inside \r\n, where `\s*` would remove the \n and join the lines
            .replace(/(?<!\r(?=\n))^\s*([-*+]\s+)?/gm, (all, mark) => (mark ? '' : all)) // Lists
            .replace(/(?<!\r(?=\n))^\s*(\d+\.\s+)?/gm, (all, mark) => (mark ? '' : all)) // Numbered lists
            .replace(/^>\s+/gm, ''); // Blockquotes
    }
}

/**
 * HTMLReader - HTML files
 */
export class HTMLReader implements Reader {
    extensions = ['html', 'htm'];

    async read(path: string): Promise<ParsedDocument> {
        const fs = await import('fs').then(m => m.promises).catch(() => null);
        if (!fs) throw new Error('File system not available');

        const content = await fs.readFile(path, 'utf-8');
        return this.parse(content, path);
    }

    parse(content: string, source?: string): ParsedDocument {
        const title = this.extractTitle(content) ?? source?.split('/').pop() ?? 'Untitled';
        const plainText = this.stripHTML(content);
        const links = this.extractLinks(content);

        return {
            id: randomUUID(),
            title,
            content: plainText,
            format: 'html',
            metadata: {
                source: source ?? 'unknown',
                size: content.length,
                wordCount: plainText.split(/\s+/).filter(Boolean).length,
                charCount: plainText.length,
                links,
            },
        };
    }

    private extractTitle(content: string): string | undefined {
        const title = content.match(/<title(?:\s[^<>]*)?>([^<]+)<\/title>/i)?.[1];
        return title && decodeEntities(title).replace(/\s+/g, ' ').trim();
    }

    private extractLinks(content: string): string[] {
        const matches = content.matchAll(/\shref\s*=\s*(?:"([^"]+)"|'([^']+)')/gi);
        return Array.from(matches).map(m => decodeEntities(m[1] ?? m[2]));
    }

    /** The text a reader sees: one line per block, table cells apart, scripts and markup left out. */
    private stripHTML(content: string): string {
        const text = withoutHidden(content)
            .replace(/\s+/g, ' ')
            .replace(/<\/(?:td|th)\s*>/gi, ' | ')
            .replace(/<\/?(?:p|div|section|article|header|footer|main|aside|nav|h[1-6]|ul|ol|table|blockquote|pre|figure|form|dl|title)\b[^<>]*>/gi, '\n\n')
            .replace(/<(?:br|hr|li|tr|dt|dd|option)\b[^<>]*>/gi, '\n')
            .replace(/<[/!?]?[a-z][^<>]*>/gi, ' ');
        return decodeEntities(text)
            .replace(/[^\S\n]+/g, ' ')
            .replace(/ ?\n ?/g, '\n')
            .replace(/\n{3,}/g, '\n\n')
            .replace(/ ([.,;:!?)])(?=\s|$)/g, '$1') // The space came from a closing tag
            .replace(/(?: \|)+/g, (bars, at, all) => (/^(?:\n|$)/.test(all.slice(at + bars.length, at + bars.length + 1)) ? '' : bars)) // At the end of a line
            .trim();
    }
}

/** Remove comments and the elements whose content is not text. An element without an end goes to the end of the page. */
function withoutHidden(html: string): string {
    const start = /<!--|<(script|style|template|noscript|svg)(?=[\s>\/])/gi;
    let kept = '';
    let from = 0;
    for (let found = start.exec(html); found; found = start.exec(html)) {
        kept += `${html.slice(from, found.index)} `;
        const end = found[1] ? new RegExp(`</${found[1]}\\s*>`, 'gi') : /-->/g;
        end.lastIndex = start.lastIndex;
        if (!end.exec(html)) return kept;
        from = start.lastIndex = end.lastIndex;
    }
    return kept + html.slice(from);
}

const ENTITIES: Record<string, string> = {
    amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', ensp: ' ', emsp: ' ', thinsp: ' ', shy: '',
    ndash: '\u2013', mdash: '\u2014', hellip: '\u2026', bull: '\u2022', middot: '\u00b7', lsquo: '\u2018', rsquo: '\u2019',
    ldquo: '\u201c', rdquo: '\u201d', laquo: '\u00ab', raquo: '\u00bb', copy: '\u00a9', reg: '\u00ae', trade: '\u2122',
    euro: '\u20ac', pound: '\u00a3', yen: '\u00a5', cent: '\u00a2', sect: '\u00a7', deg: '\u00b0', plusmn: '\u00b1',
    times: '\u00d7', divide: '\u00f7', frac12: '\u00bd', micro: '\u00b5', szlig: '\u00df', aelig: '\u00e6', AElig: '\u00c6',
    oslash: '\u00f8', Oslash: '\u00d8', rarr: '\u2192', larr: '\u2190',
};
const ACCENTS: Record<string, string> = {
    grave: '\u0300', acute: '\u0301', circ: '\u0302', tilde: '\u0303', uml: '\u0308', ring: '\u030a', cedil: '\u0327',
};

function decodeEntities(text: string): string {
    return text.replace(/&(?:#x([0-9a-f]{1,6})|#(\d{1,7})|([a-z][a-z0-9]{1,8}));/gi, (whole, hex, decimal, name) => {
        if (name) {
            const accent = /^([a-z])(grave|acute|circ|tilde|uml|ring|cedil)$/i.exec(name);
            return ENTITIES[name] ?? (accent ? (accent[1] + ACCENTS[accent[2]]).normalize('NFC') : whole);
        }
        const code = hex ? parseInt(hex, 16) : Number(decimal);
        return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code).replace('\u00a0', ' ') : whole;
    });
}

/**
 * CodeReader - Source code files
 */
export class CodeReader implements Reader {
    extensions = ['ts', 'js', 'py', 'go', 'rs', 'java', 'cpp', 'c', 'rb', 'php'];

    async read(path: string): Promise<ParsedDocument> {
        const fs = await import('fs').then(m => m.promises).catch(() => null);
        if (!fs) throw new Error('File system not available');

        const content = await fs.readFile(path, 'utf-8');
        return this.parse(content, path);
    }

    parse(content: string, source?: string): ParsedDocument {
        const title = source?.split('/').pop() ?? 'Untitled';
        const language = this.detectLanguage(source ?? '');
        const sections = this.extractFunctions(content, language);

        return {
            id: randomUUID(),
            title,
            content,
            format: 'code',
            metadata: {
                source: source ?? 'unknown',
                size: content.length,
                wordCount: content.split(/\s+/).filter(Boolean).length,
                charCount: content.length,
                headers: sections.map(s => s.title).filter(Boolean) as string[],
            },
            sections,
        };
    }

    private detectLanguage(path: string): string {
        const ext = path.split('.').pop()?.toLowerCase();
        const langMap: Record<string, string> = {
            ts: 'typescript', js: 'javascript', py: 'python',
            go: 'go', rs: 'rust', java: 'java', cpp: 'cpp',
            c: 'c', rb: 'ruby', php: 'php',
        };
        return langMap[ext ?? ''] ?? 'unknown';
    }

    private extractFunctions(content: string, language: string): Array<{ title?: string; content: string }> {
        const sections: Array<{ title?: string; content: string }> = [];

        // Simple function extraction (works for most languages)
        const patterns = [
            /(?:function|def|fn|func)\s+(\w+)/g,
            /(?:class)\s+(\w+)/g,
            /(?:const|let|var)\s+(\w+)\s*=/g,
        ];

        for (const pattern of patterns) {
            const matches = content.matchAll(pattern);
            for (const match of matches) {
                sections.push({ title: match[1], content: match[0] });
            }
        }

        if (sections.length === 0) {
            sections.push({ content });
        }

        return sections;
    }
}

type PdfText = { text: string; numpages: number };

/** `pdf-parse` 1 is a function, 2 is a class. Both are asked for the text of all pages. */
async function loadPdfParse(): Promise<(data: Uint8Array) => Promise<PdfText>> {
    let loaded: any;
    try {
        // @ts-ignore - optional package. The main file of version 1 opens a test file when an ES module loads it.
        loaded = await optionalImport('pdf-parse', () => import('pdf-parse/lib/pdf-parse.js'));
    } catch {
        // @ts-ignore - optional package
        loaded = await optionalImport('pdf-parse', () => import('pdf-parse'), { neededBy: 'Reading a PDF' });
    }
    const PDFParse = loaded.PDFParse ?? loaded.default?.PDFParse;
    // Version 1 cannot read a Buffer that is a part of a larger one
    if (!PDFParse) return (data) => (loaded.default ?? loaded)(new Uint8Array(data));
    return async (data) => {
        const parser = new PDFParse({ data: new Uint8Array(data) });
        try {
            const { text, total } = await parser.getText({ pageJoiner: '' });
            return { text, numpages: total };
        } finally {
            await parser.destroy();
        }
    };
}

/**
 * PDFReader - PDF files (lazy loads the optional package pdf-parse, version 1 or 2)
 */
export class PDFReader implements Reader {
    extensions = ['pdf'];
    private pdfParse?: (data: Uint8Array) => Promise<PdfText>;

    async read(path: string): Promise<ParsedDocument> {
        const fs = await import('fs').then(m => m.promises).catch(() => null);
        if (!fs) throw new Error('File system not available');

        const buffer = await fs.readFile(path);
        return this.parseBuffer(buffer, path);
    }

    parse(content: string, source?: string): ParsedDocument {
        // PDF needs binary, this is for text fallback
        return {
            id: randomUUID(),
            title: source?.split('/').pop() ?? 'Untitled',
            content,
            format: 'pdf',
            metadata: {
                source: source ?? 'unknown',
                size: content.length,
                wordCount: content.split(/\s+/).filter(Boolean).length,
                charCount: content.length,
            },
        };
    }

    async parseBuffer(buffer: Buffer, source?: string): Promise<ParsedDocument> {
        this.pdfParse ??= await loadPdfParse();
        const data = await this.pdfParse(buffer);
        const title = source?.split('/').pop() ?? 'Untitled PDF';

        return {
            id: randomUUID(),
            title,
            content: data.text,
            format: 'pdf',
            metadata: {
                source: source ?? 'unknown',
                size: buffer.length,
                pageCount: data.numpages,
                wordCount: data.text.split(/\s+/).filter(Boolean).length,
                charCount: data.text.length,
            },
        };
    }
}

/**
 * OfficeReader - Word, Excel and PowerPoint files, as Markdown. Needs no package.
 */
export class OfficeReader implements Reader {
    extensions = ['docx', 'docm', 'xlsx', 'xlsm', 'pptx', 'pptm'];

    async read(path: string): Promise<ParsedDocument> {
        const fs = await import('fs').then(m => m.promises).catch(() => null);
        if (!fs) throw new Error('File system not available');

        return this.parseBuffer(await fs.readFile(path), path);
    }

    /** Give a title and counts to text that was already read. Use `parseBuffer()` for the file itself. */
    parse(content: string, source?: string): ParsedDocument {
        return {
            id: randomUUID(),
            title: source?.split('/').pop() ?? 'Untitled',
            content,
            format: extensionOf(source ?? '') || 'office',
            metadata: {
                source: source ?? 'unknown',
                size: content.length,
                wordCount: content.split(/\s+/).filter(Boolean).length,
                charCount: content.length,
            },
        };
    }

    async parseBuffer(buffer: Buffer, source: string, extension: string = extensionOf(source)): Promise<ParsedDocument> {
        const { officeText } = await import('./office');
        const parsed = this.parse(await officeText(buffer, extension, source), source);
        parsed.metadata.size = buffer.length;
        return parsed;
    }
}

function extensionOf(path: string): string {
    return /\.([^./\\]+)$/.exec(path)?.[1].toLowerCase() ?? '';
}

/**
 * Create a reader by type
 */
export function createReader(type: 'text' | 'markdown' | 'html' | 'code' | 'pdf' | 'office'): Reader {
    switch (type) {
        case 'text': return new TextReader();
        case 'markdown': return new MarkdownReader();
        case 'html': return new HTMLReader();
        case 'code': return new CodeReader();
        case 'pdf': return new PDFReader();
        case 'office': return new OfficeReader();
        default: return new TextReader();
    }
}

/**
 * Get reader for file path
 */
export function getReaderForPath(path: string): Reader {
    const ext = path.split('.').pop()?.toLowerCase() ?? '';

    const readers = [
        new MarkdownReader(),
        new HTMLReader(),
        new CodeReader(),
        new PDFReader(),
        new OfficeReader(),
        new TextReader(),
    ];

    return readers.find(r => r.extensions.includes(ext)) ?? new TextReader();
}

/**
 * Read any supported file
 */
export async function readDocument(path: string): Promise<ParsedDocument> {
    const reader = getReaderForPath(path);
    return reader.read(path);
}

// Default exports
export default {
    TextReader,
    MarkdownReader,
    HTMLReader,
    CodeReader,
    PDFReader,
    OfficeReader,
    createReader,
    getReaderForPath,
    readDocument,
};

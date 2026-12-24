/**
 * Document Readers - Parse various document formats
 * 
 * Provides readers for text, markdown, PDF, HTML, and code files.
 * Uses lazy loading for heavy parsers (PDF).
 * 
 * @example
 * ```typescript
 * import { TextReader, MarkdownReader, createReader } from 'praisonai';
 * 
 * const reader = createReader('markdown');
 * const content = await reader.read('docs/guide.md');
 * ```
 */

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
        const matches = content.matchAll(/\[([^\]]+)\]\(([^)]+)\)/g);
        return Array.from(matches).map(m => m[2]);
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
        return content
            .replace(/^#{1,6}\s+/gm, '') // Headers
            .replace(/\*\*(.+?)\*\*/g, '$1') // Bold
            .replace(/\*(.+?)\*/g, '$1') // Italic
            .replace(/`(.+?)`/g, '$1') // Inline code
            .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1') // Links
            // `^` also matches inside \r\n, where `\s*` would remove the \n and join the lines
            .replace(/(?<!\r(?=\n))^\s*[-*+]\s+/gm, '') // Lists
            .replace(/(?<!\r(?=\n))^\s*\d+\.\s+/gm, '') // Numbered lists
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
        const match = content.match(/<title>([^<]+)<\/title>/i);
        return match?.[1];
    }

    private extractLinks(content: string): string[] {
        const matches = content.matchAll(/href="([^"]+)"/g);
        return Array.from(matches).map(m => m[1]);
    }

    private stripHTML(content: string): string {
        return content
            .replace(/<script[\s\S]*?<\/script>/gi, '')
            .replace(/<style[\s\S]*?<\/style>/gi, '')
            .replace(/<[^>]+>/g, ' ')
            .replace(/\s+/g, ' ')
            .trim();
    }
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

/**
 * PDFReader - PDF files (lazy loads pdf-parse)
 */
export class PDFReader implements Reader {
    extensions = ['pdf'];
    private pdfParse: any = null;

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
        // Lazy load pdf-parse
        if (!this.pdfParse) {
            try {
                // @ts-ignore - dynamic import
                this.pdfParse = (await import('pdf-parse')).default;
            } catch {
                throw new Error('pdf-parse not installed. Install with: npm install pdf-parse');
            }
        }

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
 * Create a reader by type
 */
export function createReader(type: 'text' | 'markdown' | 'html' | 'code' | 'pdf'): Reader {
    switch (type) {
        case 'text': return new TextReader();
        case 'markdown': return new MarkdownReader();
        case 'html': return new HTMLReader();
        case 'code': return new CodeReader();
        case 'pdf': return new PDFReader();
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
    createReader,
    getReaderForPath,
    readDocument,
};

/**
 * Built-in Tools - Common utility tools
 * 
 * Provides file, search, and web scraping tools.
 */

import { safeFetchText } from '../utils/url-safety';
import { randomUUID } from '../utils/uuid';
import { isSecretFile } from './local/secret-files';

/**
 * Tool result
 */
export interface ToolResult<T = any> {
    success: boolean;
    data?: T;
    error?: string;
}

// ============================================================================
// FILE TOOLS
// ============================================================================

/** The last value of `readFile` and `grepFiles`. Only your code can give it: a model is not told of it, and what it sends there is not used. */
export interface SecretFileOptions {
    /** Read `.env` files, private keys and files of credentials too (default: false) */
    allowSecretFiles?: boolean;
}

/** Whether `path`, or the file that it links to, is a file of keys or passwords by its name. */
async function holdsSecrets(path: string, options?: SecretFileOptions): Promise<boolean> {
    if (options?.allowSecretFiles === true) return false;
    if (isSecretFile(path)) return true;
    const fs = await import('fs').then(m => m.promises);
    return isSecretFile(await fs.realpath(path));
}

/**
 * Read file tool. Files that can hold keys or passwords, such as `.env`, need `allowSecretFiles`.
 */
export async function readFile(path: string, ...[options]: [SecretFileOptions?]): Promise<ToolResult<string>> {
    try {
        const fs = await import('fs').then(m => m.promises);
        if (await holdsSecrets(path, options)) {
            return { success: false, error: `${path} can hold keys or passwords, so it was not read. Your code can allow it with { allowSecretFiles: true }.` };
        }
        const content = await fs.readFile(path, 'utf-8');
        return { success: true, data: content };
    } catch (error) {
        return { success: false, error: String(error) };
    }
}

/**
 * Write file tool
 */
export async function writeFile(path: string, content: string): Promise<ToolResult<void>> {
    try {
        const fs = await import('fs').then(m => m.promises);
        await fs.writeFile(path, content, 'utf-8');
        return { success: true };
    } catch (error) {
        return { success: false, error: String(error) };
    }
}

/**
 * List directory tool
 */
export async function listDir(path: string): Promise<ToolResult<string[]>> {
    try {
        const fs = await import('fs').then(m => m.promises);
        const entries = await fs.readdir(path);
        return { success: true, data: entries };
    } catch (error) {
        return { success: false, error: String(error) };
    }
}

/**
 * File exists tool
 */
export async function fileExists(path: string): Promise<ToolResult<boolean>> {
    try {
        const fs = await import('fs').then(m => m.promises);
        await fs.access(path);
        return { success: true, data: true };
    } catch {
        return { success: true, data: false };
    }
}

/**
 * Get file stats
 */
export async function fileStats(path: string): Promise<ToolResult<{ size: number; isDirectory: boolean; mtime: number }>> {
    try {
        const fs = await import('fs').then(m => m.promises);
        const stats = await fs.stat(path);
        return {
            success: true,
            data: {
                size: stats.size,
                isDirectory: stats.isDirectory(),
                mtime: stats.mtime.getTime(),
            },
        };
    } catch (error) {
        return { success: false, error: String(error) };
    }
}

// ============================================================================
// SEARCH TOOLS
// ============================================================================

/**
 * Simple text search in content
 */
export function searchText(content: string, query: string, options?: { caseSensitive?: boolean }): ToolResult<{ matches: number; lines: number[] }> {
    const caseSensitive = options?.caseSensitive ?? false;
    const searchContent = caseSensitive ? content : content.toLowerCase();
    const searchQuery = caseSensitive ? query : query.toLowerCase();

    const lines = content.split('\n');
    const matchingLines: number[] = [];
    let matches = 0;

    for (let i = 0; i < lines.length; i++) {
        const line = caseSensitive ? lines[i] : lines[i].toLowerCase();
        const lineMatches = (line.match(new RegExp(searchQuery.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g')) ?? []).length;
        if (lineMatches > 0) {
            matchingLines.push(i + 1);
            matches += lineMatches;
        }
    }

    return { success: true, data: { matches, lines: matchingLines } };
}

/**
 * Grep-like search in files. Files that can hold keys or passwords, such as `.env`, are left out
 * and named in `skipped`; `grepFiles(pattern, paths, {}, { allowSecretFiles: true })` searches them too.
 */
export async function grepFiles(
    pattern: string,
    paths: string[],
    options?: { caseSensitive?: boolean },
    ...[secrets]: [SecretFileOptions?]
): Promise<ToolResult<Array<{ file: string; line: number; content: string }>> & { skipped?: string[] }> {
    try {
        const fs = await import('fs').then(m => m.promises);
        const results: Array<{ file: string; line: number; content: string }> = [];

        const skipped: string[] = [];
        const regex = new RegExp(pattern, options?.caseSensitive ? 'g' : 'gi');

        for (const path of paths) {
            try {
                if (await holdsSecrets(path, secrets)) {
                    skipped.push(path);
                    continue;
                }
                const content = await fs.readFile(path, 'utf-8');
                const lines = content.split('\n');

                for (let i = 0; i < lines.length; i++) {
                    if (regex.test(lines[i])) {
                        results.push({
                            file: path,
                            line: i + 1,
                            content: lines[i].trim(),
                        });
                    }
                    regex.lastIndex = 0;
                }
            } catch {
                // Skip files that can't be read
            }
        }

        return { success: true, data: results, ...(skipped.length && { skipped }) };
    } catch (error) {
        return { success: false, error: String(error) };
    }
}

// ============================================================================
// WEB TOOLS
// ============================================================================

/**
 * Fetch URL content. Addresses inside your own machine or network are refused,
 * also after a redirect, unless ALLOW_LOCAL_CRAWL=true. Works on Node only, and connects
 * directly, not through a proxy.
 */
export async function fetchUrl(url: string, options?: { headers?: Record<string, string> }): Promise<ToolResult<string>> {
    try {
        const { status, text } = await safeFetchText(String(url).trim(), { headers: options?.headers });

        if (status < 200 || status >= 300) {
            return { success: false, error: `HTTP ${status}` };
        }

        return { success: true, data: text };
    } catch (error) {
        return { success: false, error: String(error) };
    }
}

/**
 * Simple HTML to text converter
 */
export function htmlToText(html: string): string {
    return html
        .replace(/<script[^>]*>[\s\S]*?<\/script>/gi, '')
        .replace(/<style[^>]*>[\s\S]*?<\/style>/gi, '')
        .replace(/<[^>]+>/g, ' ')
        .replace(/\s+/g, ' ')
        .replace(/&nbsp;/g, ' ')
        .replace(/&amp;/g, '&')
        .replace(/&lt;/g, '<')
        .replace(/&gt;/g, '>')
        .replace(/&quot;/g, '"')
        .trim();
}

/**
 * Scrape webpage. The same addresses are refused as in {@link fetchUrl}.
 */
export async function scrapeUrl(url: string): Promise<ToolResult<{ title: string; text: string; links: string[] }>> {
    const result = await fetchUrl(url);
    if (!result.success) return result as ToolResult<any>;

    const html = result.data!;

    // Extract title
    const titleMatch = html.match(/<title[^>]*>([^<]+)<\/title>/i);
    const title = titleMatch ? titleMatch[1].trim() : '';

    // Extract links
    const linkRegex = /href=["']([^"']+)["']/gi;
    const links: string[] = [];
    let match;
    while ((match = linkRegex.exec(html)) !== null) {
        if (match[1].startsWith('http')) {
            links.push(match[1]);
        }
    }

    // Convert to text
    const text = htmlToText(html);

    return {
        success: true,
        data: { title, text: text.slice(0, 10000), links: links.slice(0, 100) },
    };
}

// ============================================================================
// UTILITY TOOLS
// ============================================================================

/** Shell metacharacters that enable command chaining or substitution */
const SHELL_METACHAR_PATTERN = /[;|&`><]|\$\([^)]*\)|\$\{/;

function containsShellMetacharacters(command: string): boolean {
    return SHELL_METACHAR_PATTERN.test(command);
}

function parseCommandParts(command: string): string[] {
    const parts = command.trim().match(/(?:[^\s"']+|"[^"]*"|'[^']*')+/g) ?? [];
    return parts.map((part) => part.replace(/^["']|["']$/g, ''));
}

/**
 * Execute shell command (safe version - read-only commands)
 */
export async function shell(command: string): Promise<ToolResult<string>> {
    const safeCommands = ['ls', 'cat', 'head', 'tail', 'wc', 'grep', 'find', 'echo', 'date', 'pwd', 'which'];
    const trimmed = command.trim();

    if (!trimmed) {
        return { success: false, error: 'Empty command' };
    }

    if (containsShellMetacharacters(trimmed)) {
        return { success: false, error: 'Shell metacharacters are not allowed' };
    }

    const parts = parseCommandParts(trimmed);
    const cmd = parts[0];

    if (!safeCommands.includes(cmd)) {
        return { success: false, error: `Command not allowed: ${cmd}` };
    }

    // These options of find run another program, delete or write.
    if (cmd === 'find' && parts.some((part) => /^-(exec|execdir|ok|okdir|delete|fls|fprint0?|fprintf)$/.test(part))) {
        return { success: false, error: 'find may only search here' };
    }

    try {
        const { runProcess } = await import('./local/run-process');

        const result = await runProcess(cmd, parts.slice(1), { timeoutMs: 5000, maxOutput: 1024 * 1024 });
        if (result.stopped) {
            return { success: false, error: 'Stopped after 5 seconds' };
        }
        if (result.exitCode !== 0) {
            return { success: false, error: result.stderr || `Exit code ${result.exitCode}` };
        }

        return { success: true, data: result.stdout || result.stderr };
    } catch (error: any) {
        return { success: false, error: error.message ?? String(error) };
    }
}

/**
 * JSON parse tool
 */
export function parseJson<T = any>(text: string): ToolResult<T> {
    try {
        const data = JSON.parse(text);
        return { success: true, data };
    } catch (error) {
        return { success: false, error: String(error) };
    }
}

/**
 * Current time tool
 */
export function getCurrentTime(): ToolResult<{ iso: string; unix: number; formatted: string }> {
    const now = new Date();
    return {
        success: true,
        data: {
            iso: now.toISOString(),
            unix: now.getTime(),
            formatted: now.toLocaleString(),
        },
    };
}

// ============================================================================
// TOOL REGISTRY
// ============================================================================

/**
 * Built-in tools registry
 */
export const builtinTools = {
    // File tools
    readFile,
    writeFile,
    listDir,
    fileExists,
    fileStats,
    // Search tools
    searchText,
    grepFiles,
    // Web tools
    fetchUrl,
    scrapeUrl,
    htmlToText,
    // Utility tools
    shell,
    parseJson,
    getCurrentTime,
};

// Default export
export default builtinTools;

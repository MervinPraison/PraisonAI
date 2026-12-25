/**
 * Knowledge command - A knowledge base that later commands can read
 */

import { SavedList, openStore } from '../runtime/local-store';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitMissingArg, handleCommandError } from '../output/errors';
import * as fs from 'fs';
import * as path from 'path';

export interface KnowledgeOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  db?: string;
}

/** A text to keep, and where it came from. */
interface Source { name: string; content: string }

/** Longer texts are kept in pieces, so that a search finds the part that answers. */
const PIECE = 1000;

async function readFile(file: string, name = path.basename(file)): Promise<Source> {
  const { readFileText } = await import('../../knowledge/source-text');
  const content = await readFileText(file);
  if (!content.trim()) throw new Error(`No text found in ${file}`);
  return { name, content };
}

/** The documents below a folder. Hidden folders and files, node_modules, pictures, sound and video are left out. */
async function readFolder(root: string): Promise<Source[]> {
  const { isMediaFile, listFiles } = await import('../../knowledge/source-text');
  const sources: Source[] = [];
  for (const file of await listFiles(root, { skipHiddenDirs: true, skipDependencies: true })) {
    if (path.basename(file).startsWith('.') || isMediaFile(file)) continue;
    try {
      sources.push(await readFile(file, path.relative(root, file)));
    } catch (error) {
      console.error(`Left out: ${(error as Error).message}`);
    }
  }
  if (sources.length === 0) throw new Error(`No files with text found in ${root}`);
  return sources;
}

async function readUrl(url: string): Promise<Source> {
  const { readUrlText } = await import('../../knowledge/source-text');
  return { name: url, content: await readUrlText(url) };
}

/** Text that only looks like a file gives an error, rather than an entry that says "./notes.pdf". */
const looksLikeFile = (text: string) => !/\s/.test(text) && (/^(\.{1,2}|~)?\//.test(text) || /\.(txt|md|csv|json|xml|html?|pdf|docx?|xlsx?|pptx?|zip)$/i.test(text));

export async function execute(args: string[], options: KnowledgeOptions): Promise<void> {
  const action = args[0] || 'help';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'add':
      case 'search':
      case 'list':
      case 'clear': {
        const { store, place } = await openStore(options);
        const kb = new SavedList(store, 'knowledge');
        if (action === 'add') await addKnowledge(kb, actionArgs, outputFormat, place);
        else if (action === 'search') await searchKnowledge(kb, actionArgs, outputFormat);
        else if (action === 'clear') await clearKnowledge(kb, outputFormat);
        else await listKnowledge(kb, outputFormat, place);
        break;
      }
      case 'help':
      default:
        await showHelp(outputFormat);
        break;
    }
  } catch (error) {
    await handleCommandError(outputFormat, error);
  }
}

async function addKnowledge(kb: SavedList, args: string[], outputFormat: string, place: string): Promise<void> {
  const source = args[0];
  if (!source) {
    await exitMissingArg(outputFormat, 'Please provide a file path or text content');
  }

  let sources: Source[];
  if (/^https?:\/\/\S+$/i.test(source)) sources = [await readUrl(source)];
  else if (!fs.existsSync(source)) {
    if (args.length === 1 && looksLikeFile(source)) throw new Error(`File not found: ${source}`);
    sources = [{ name: 'text-input', content: args.join(' ') }];
  } else sources = fs.statSync(source).isDirectory() ? await readFolder(source) : [await readFile(source)];

  const { Chunking } = await import('../../knowledge/chunking');
  const chunking = new Chunking({ chunkSize: PIECE, overlap: 100 });
  const ids: string[] = [];
  let contentLength = 0;
  for (const { name, content } of sources) {
    contentLength += content.length;
    const pieces = content.length > PIECE ? chunking.chunk(content).map((piece) => piece.content) : [content];
    for (const [index, piece] of pieces.entries()) {
      ids.push(await kb.add(piece, {
        role: 'system',
        metadata: {
          type: 'text', source: name, addedAt: new Date().toISOString(),
          ...(pieces.length > 1 ? { part: index + 1, parts: pieces.length } : {}),
        },
      }));
    }
  }
  const sourceName = sources.length === 1 ? sources[0].name : source;

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      added: true,
      id: ids[0],
      source: sourceName,
      contentLength,
      documents: sources.length,
      entries: ids.length,
      persistent: true
    }));
  } else {
    await pretty.success(`Knowledge added from: ${sourceName}`);
    await pretty.dim(`${sources.length > 1 ? `${sources.length} documents, ` : ''}${ids.length === 1 ? '' : `${ids.length} entries, `}content length: ${contentLength} characters, saved in ${place}`);
  }
}

async function clearKnowledge(kb: SavedList, outputFormat: string): Promise<void> {
  const cleared = await kb.clear();
  if (outputFormat === 'json') outputJson(formatSuccess({ cleared: true, count: cleared }));
  else await pretty.success(`Knowledge cleared: ${cleared} entries`);
}

async function searchKnowledge(kb: SavedList, args: string[], outputFormat: string): Promise<void> {
  const query = args.join(' ');
  if (!query) {
    await exitMissingArg(outputFormat, 'Please provide a search query');
  }

  const results = (await kb.search(query)).map(({ entry }) => entry);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      query,
      results: results.map(r => ({
        id: r.id,
        content: r.content,
        metadata: r.metadata
      })),
      count: results.length
    }));
  } else {
    await pretty.heading(`Search Results for: "${query}"`);
    if (results.length === 0) {
      await pretty.info('No matching knowledge found');
    } else {
      for (const result of results) {
        await pretty.plain(`  • ${result.content.substring(0, 100)}${result.content.length > 100 ? '...' : ''}`);
        if (result.metadata?.source) {
          await pretty.dim(`    Source: ${result.metadata.source}`);
        }
      }
    }
    await pretty.newline();
    await pretty.info(`Found: ${results.length} results`);
  }
}

async function listKnowledge(kb: SavedList, outputFormat: string, place: string): Promise<void> {
  const entries = await kb.all();

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      entries: entries.map((e) => ({
        id: e.id,
        type: e.metadata?.type ?? 'text',
        contentPreview: e.content.substring(0, 100),
        source: e.metadata?.source
      })),
      count: entries.length,
      persistent: true
    }));
  } else {
    await pretty.heading('Knowledge Base Entries');
    await pretty.dim(`(${place})`);
    if (entries.length === 0) {
      await pretty.info('No knowledge entries found');
    } else {
      for (const entry of entries) {
        await pretty.plain(`  • ${entry.content.substring(0, 80)}${entry.content.length > 80 ? '...' : ''}`);
        if (entry.metadata?.source) {
          await pretty.dim(`    Source: ${entry.metadata.source}`);
        }
      }
    }
    await pretty.newline();
    await pretty.info(`Total: ${entries.length} entries`);
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'knowledge',
    subcommands: [
      { name: 'add <source>', description: 'Add a text, a file (text, PDF, Word, Excel or PowerPoint), a folder or a web page' },
      { name: 'search <query>', description: 'Search knowledge base' },
      { name: 'list', description: 'List all knowledge entries' },
      { name: 'clear', description: 'Remove every knowledge entry' },
      { name: 'help', description: 'Show this help' }
    ],
    options: [
      { name: '--db <url>', description: 'Keep entries in this database (sqlite:./data.db) instead of the PraisonAI folder' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Knowledge Command');
    await pretty.plain('Manage knowledge base for RAG\n');
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(25)} ${cmd.description}`);
    }
    await pretty.newline();
    await pretty.plain('Options:');
    for (const opt of help.options) {
      await pretty.plain(`  ${opt.name.padEnd(20)} ${opt.description}`);
    }
    await pretty.newline();
    await pretty.dim('Examples:');
    await pretty.dim('  praisonai-ts knowledge add "Important fact"');
    await pretty.dim('  praisonai-ts knowledge add ./docs');
    await pretty.dim('  praisonai-ts chat "What do the docs say?" --knowledge');
    await pretty.dim('  praisonai-ts knowledge list --db sqlite:./data.db');
  }
}

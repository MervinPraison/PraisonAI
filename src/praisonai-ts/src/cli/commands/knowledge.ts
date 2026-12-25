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

export async function execute(args: string[], options: KnowledgeOptions): Promise<void> {
  const action = args[0] || 'help';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'add':
      case 'search':
      case 'list': {
        const { store, place } = await openStore(options);
        const kb = new SavedList(store, 'knowledge');
        if (action === 'add') await addKnowledge(kb, actionArgs, outputFormat, place);
        else if (action === 'search') await searchKnowledge(kb, actionArgs, outputFormat);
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

  let content: string;
  let sourceName: string;

  // Check if it's a file path
  if (fs.existsSync(source)) {
    content = fs.readFileSync(source, 'utf-8');
    sourceName = path.basename(source);
  } else {
    // Treat as direct text content
    content = args.join(' ');
    sourceName = 'text-input';
  }

  const id = await kb.add(content, {
    role: 'system',
    metadata: { type: 'text', source: sourceName, addedAt: new Date().toISOString() }
  });

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      added: true,
      id,
      source: sourceName,
      contentLength: content.length,
      persistent: true
    }));
  } else {
    await pretty.success(`Knowledge added from: ${sourceName}`);
    await pretty.dim(`Content length: ${content.length} characters, saved in ${place}`);
  }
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
      { name: 'add <file|text>', description: 'Add knowledge from file or text' },
      { name: 'search <query>', description: 'Search knowledge base' },
      { name: 'list', description: 'List all knowledge entries' },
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
    await pretty.dim('  praisonai-ts knowledge list --db sqlite:./data.db');
  }
}

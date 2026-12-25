/**
 * Memory command - Memories that later commands can read
 */

import { SavedList, openStore } from '../runtime/local-store';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitMissingArg, handleCommandError } from '../output/errors';

export interface MemoryOptions {
  userId?: string;
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  db?: string;
}

export async function execute(args: string[], options: MemoryOptions): Promise<void> {
  const action = args[0] || 'list';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'list':
      case 'add':
      case 'search':
      case 'clear': {
        const { store, place } = await openStore(options);
        const memory = new SavedList(store, 'memory', options.userId);
        if (action === 'list') await listMemories(memory, outputFormat, place);
        else if (action === 'add') await addMemory(memory, actionArgs, outputFormat, place);
        else if (action === 'search') await searchMemory(memory, actionArgs, outputFormat);
        else await clearMemory(memory, outputFormat);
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

async function listMemories(memory: SavedList, outputFormat: string, place: string): Promise<void> {
  const entries = (await memory.all()).map(({ id, content, role, createdAt, metadata }) =>
    ({ id, content, role, timestamp: createdAt, metadata }));

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      memories: entries,
      count: entries.length,
      persistent: true
    }));
  } else {
    await pretty.heading('Memory Entries');
    await pretty.dim(`(${place})`);
    if (entries.length === 0) {
      await pretty.info('No memories stored');
    } else {
      for (const entry of entries) {
        await pretty.plain(`  • ${entry.content.substring(0, 100)}${entry.content.length > 100 ? '...' : ''}`);
        if (entry.timestamp) {
          await pretty.dim(`    Created: ${new Date(entry.timestamp).toISOString()}`);
        }
      }
    }
    await pretty.newline();
    await pretty.info(`Total: ${entries.length} memories`);
  }
}

async function addMemory(memory: SavedList, args: string[], outputFormat: string, place: string): Promise<void> {
  const content = args.join(' ');
  if (!content) {
    await exitMissingArg(outputFormat, 'Please provide content to add');
  }

  const id = await memory.add(content);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ added: content, id, persistent: true }));
  } else {
    await pretty.success('Memory added');
    await pretty.dim(`Saved in ${place}`);
  }
}

async function searchMemory(memory: SavedList, args: string[], outputFormat: string): Promise<void> {
  const query = args.join(' ');
  if (!query) {
    await exitMissingArg(outputFormat, 'Please provide a search query');
  }

  const results = (await memory.search(query)).map(({ entry: { id, content, role, createdAt, metadata }, score }) =>
    ({ entry: { id, content, role, timestamp: createdAt, metadata }, score }));

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      query,
      results,
      count: results.length
    }));
  } else {
    await pretty.heading(`Search Results for: "${query}"`);
    if (results.length === 0) {
      await pretty.info('No matching memories found');
    } else {
      for (const result of results) {
        const content = result.entry.content;
        await pretty.plain(`  • ${content.substring(0, 100)}${content.length > 100 ? '...' : ''}`);
        await pretty.dim(`    Score: ${result.score.toFixed(3)}`);
      }
    }
    await pretty.newline();
    await pretty.info(`Found: ${results.length} results`);
  }
}

async function clearMemory(memory: SavedList, outputFormat: string): Promise<void> {
  const removed = await memory.clear();

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ cleared: true, removed }));
  } else {
    await pretty.success(`Memory cleared: ${removed} removed`);
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'memory',
    subcommands: [
      { name: 'list', description: 'List all memories' },
      { name: 'add <content>', description: 'Add a new memory' },
      { name: 'search <query>', description: 'Search memories' },
      { name: 'clear', description: 'Clear all memories' },
      { name: 'help', description: 'Show this help' }
    ],
    options: [
      { name: '--db <url>', description: 'Keep memories in this database (sqlite:./data.db) instead of the PraisonAI folder' },
      { name: '--user-id', description: 'User ID for memory isolation' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Memory Command');
    await pretty.plain('Manage agent memory storage\n');
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(20)} ${cmd.description}`);
    }
    await pretty.newline();
    await pretty.plain('Options:');
    for (const opt of help.options) {
      await pretty.plain(`  ${opt.name.padEnd(20)} ${opt.description}`);
    }
    await pretty.newline();
    await pretty.dim('Examples:');
    await pretty.dim('  praisonai-ts memory add "Remember this"');
    await pretty.dim('  praisonai-ts memory list --db sqlite:./data.db');
  }
}

/**
 * Vector command - Vector store management with full operations
 */

import { SavedList, openStore } from '../runtime/local-store';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitMissingArg, handleCommandError } from '../output/errors';
import { printCommandHelp } from '../output/help';

export interface VectorOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  store?: string;
  db?: string;
}

/** Documents are matched by their words: the CLI stores text, not embeddings (see `praisonai-ts embed`). */
async function getVectorStore(options: VectorOptions): Promise<SavedList> {
  if (options.store !== undefined && options.store !== 'memory') {
    throw new Error(`The CLI cannot use the ${options.store} vector store. Use it from code, or leave out --store.`);
  }
  return new SavedList((await openStore(options)).store, 'vector');
}

export async function execute(args: string[], options: VectorOptions): Promise<void> {
  const action = args[0] || 'help';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'add':
        await addVector(actionArgs, options, outputFormat);
        break;
      case 'search':
        await searchVector(actionArgs, options, outputFormat);
        break;
      case 'stats':
        await showStats(options, outputFormat);
        break;
      case 'list':
        await listVectors(options, outputFormat);
        break;
      case 'clear':
        await clearVectors(options, outputFormat);
        break;
      case 'providers':
        await listProviders(outputFormat);
        break;
      case 'info':
        await showInfo(outputFormat);
        break;
      case 'help':
      default:
        await showHelp(outputFormat);
        break;
    }
  } catch (error) {
    await handleCommandError(outputFormat, error);
  }
}

async function addVector(args: string[], options: VectorOptions, outputFormat: string): Promise<void> {
  const content = args.join(' ');
  if (!content) {
    await exitMissingArg(outputFormat, 'Please provide content to add');
  }

  const store = await getVectorStore(options);
  const id = await store.add(content);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      added: true,
      id,
      contentLength: content.length
    }));
  } else {
    await pretty.success(`Vector added: ${id}`);
    await pretty.dim(`Content length: ${content.length} characters`);
  }
}

async function searchVector(args: string[], options: VectorOptions, outputFormat: string): Promise<void> {
  const query = args.join(' ');
  if (!query) {
    await exitMissingArg(outputFormat, 'Please provide a search query');
  }

  const store = await getVectorStore(options);
  const results = (await store.search(query)).slice(0, 5);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      query,
      results: results.map(r => ({
        id: r.entry.id,
        content: r.entry.content,
        score: r.score
      })),
      count: results.length
    }));
  } else {
    await pretty.heading(`Search Results for: "${query}"`);
    if (results.length === 0) {
      await pretty.info('No matching vectors found');
    } else {
      for (const result of results) {
        await pretty.plain(`  • ${result.entry.content.substring(0, 80)}${result.entry.content.length > 80 ? '...' : ''}`);
        await pretty.dim(`    Score: ${result.score.toFixed(3)} | ID: ${result.entry.id}`);
      }
    }
    await pretty.newline();
    await pretty.info(`Found: ${results.length} results`);
  }
}

async function showStats(options: VectorOptions, outputFormat: string): Promise<void> {
  const store = await getVectorStore(options);
  const entries = await store.all();
  const stats = { count: entries.length, totalChars: entries.reduce((sum, entry) => sum + entry.content.length, 0) };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(stats));
  } else {
    await pretty.heading('Vector Store Statistics');
    await pretty.plain(`  Entries: ${stats.count}`);
    await pretty.plain(`  Total Characters: ${stats.totalChars}`);
  }
}

async function listVectors(options: VectorOptions, outputFormat: string): Promise<void> {
  const store = await getVectorStore(options);
  const entries = await store.all();

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      entries: entries.map(e => ({
        id: e.id,
        content: e.content,
        createdAt: e.createdAt
      })),
      count: entries.length
    }));
  } else {
    await pretty.heading('Vector Store Entries');
    if (entries.length === 0) {
      await pretty.info('No vectors stored');
    } else {
      for (const entry of entries) {
        await pretty.plain(`  • ${entry.content.substring(0, 60)}${entry.content.length > 60 ? '...' : ''}`);
        await pretty.dim(`    ID: ${entry.id}`);
      }
    }
    await pretty.newline();
    await pretty.info(`Total: ${entries.length} entries`);
  }
}

async function clearVectors(options: VectorOptions, outputFormat: string): Promise<void> {
  const store = await getVectorStore(options);
  const removed = await store.clear();

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ cleared: true, removed }));
  } else {
    await pretty.success(`Vector store cleared: ${removed} removed`);
  }
}

async function showInfo(outputFormat: string): Promise<void> {
  const info = {
    feature: 'Vector Stores',
    description: 'Vector database integrations for embeddings and similarity search',
    providers: [
      { name: 'MemoryVectorStore', description: 'In-memory vector store for development' },
      { name: 'PineconeVectorStore', description: 'Pinecone cloud vector database' },
      { name: 'WeaviateVectorStore', description: 'Weaviate vector search engine' },
      { name: 'QdrantVectorStore', description: 'Qdrant vector database' },
      { name: 'ChromaVectorStore', description: 'ChromaDB embedding database' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(info));
  } else {
    await pretty.heading('Vector Stores');
    await pretty.plain(info.description);
    await pretty.newline();
    await pretty.plain('Available Providers:');
    for (const p of info.providers) {
      await pretty.plain(`  • ${p.name}: ${p.description}`);
    }
  }
}

async function listProviders(outputFormat: string): Promise<void> {
  const providers = [
    { name: 'memory', description: 'In-memory vector store (default)', available: true },
    { name: 'pinecone', description: 'Pinecone vector database', available: true },
    { name: 'weaviate', description: 'Weaviate vector database', available: true },
    { name: 'qdrant', description: 'Qdrant vector database', available: true },
    { name: 'chroma', description: 'ChromaDB vector database', available: true }
  ];

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ providers }));
  } else {
    await pretty.heading('Vector Store Providers');
    for (const p of providers) {
      const status = p.available ? '✓' : '✗';
      await pretty.plain(`  ${status} ${p.name.padEnd(15)} ${p.description}`);
    }
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'vector',
    description: 'Vector store management for embeddings and similarity search',
    subcommands: [
      { name: 'add <content>', description: 'Add document to vector store' },
      { name: 'search <query>', description: 'Search vector store' },
      { name: 'stats', description: 'Show vector store statistics' },
      { name: 'list', description: 'List all vectors' },
      { name: 'clear', description: 'Clear vector store' },
      { name: 'providers', description: 'List available vector store providers' },
      { name: 'help', description: 'Show this help' }
    ],
    flags: [
      { name: '--db', description: 'Keep documents in this database (sqlite:./data.db) instead of the PraisonAI folder' }
    ]
  };

  await printCommandHelp(outputFormat, help, {
    heading: 'Vector Command',
    examples: [
      'praisonai-ts vector add "Hello world"',
      'praisonai-ts vector search "hello"',
      'praisonai-ts vector stats'
    ]
  });
}

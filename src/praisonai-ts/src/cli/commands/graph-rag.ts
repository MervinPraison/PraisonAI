/**
 * Graph RAG command - Graph-based retrieval augmented generation
 */

import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitMissingArg, handleCommandError } from '../output/errors';
import { cliPath, readJson, updateJson } from '../runtime/local-store';
import { GraphRAG, GraphStore, type GraphData } from '../../knowledge/graph-rag';

export interface GraphRagOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

export async function execute(args: string[], options: GraphRagOptions): Promise<void> {
  const action = args[0] || 'help';
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'add':
        await addDocument(args.slice(1), outputFormat);
        break;
      case 'relate':
        await relate(args.slice(1), outputFormat);
        break;
      case 'search':
        await search(args.slice(1).join(' '), outputFormat);
        break;
      case 'list':
        await list(outputFormat);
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

const graphFile = () => cliPath('graph.json');
const saved = (): GraphData => readJson(graphFile(), { nodes: [], edges: [] });

/** Change the saved graph. Commands that run at the same time keep each other's changes. */
function change(work: (store: GraphStore) => void): Promise<void> {
  return updateJson<GraphData>(graphFile(), { nodes: [], edges: [] }, (data) => {
    const store = GraphStore.from(data);
    work(store);
    Object.assign(data, store.toJSON());
  });
}

async function addDocument([id, ...words]: string[], outputFormat: string): Promise<void> {
  const content = words.join(' ');
  if (!id || !content) await exitMissingArg(outputFormat, 'Please provide an id and a text: graph-rag add <id> <text>');
  await change((store) => store.addNode({ id, type: 'document', content }));
  if (outputFormat === 'json') outputJson(formatSuccess({ added: true, id }));
  else await pretty.success(`Added to the graph: ${id}`);
}

async function relate([source, type, target]: string[], outputFormat: string): Promise<void> {
  if (!source || !type || !target) {
    await exitMissingArg(outputFormat, 'Please provide two ids and how they relate: graph-rag relate <source> <type> <target>');
  }
  await change((store) => {
    for (const id of [source, target]) {
      if (!store.getNode(id)) throw new Error(`There is no document "${id}" in the graph. Add it first: graph-rag add ${id} <text>`);
    }
    new GraphRAG({ graphStore: store }).addRelationship(source, target, type);
  });
  if (outputFormat === 'json') outputJson(formatSuccess({ related: true, source, type, target }));
  else await pretty.success(`${source} ${type} ${target}`);
}

async function search(query: string, outputFormat: string): Promise<void> {
  if (!query) await exitMissingArg(outputFormat, 'Please provide a search query');
  const graph = new GraphRAG({ graphStore: GraphStore.from(saved()) });
  const results = await graph.search(query);
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ query, results, count: results.length }));
    return;
  }
  await pretty.heading(`Search Results for: "${query}"`);
  if (results.length === 0) await pretty.info('No matching documents found');
  for (const { id, content } of results) await pretty.plain(`  • ${id}: ${content.split('\n').join('\n      ')}`);
}

async function list(outputFormat: string): Promise<void> {
  const { nodes, edges } = saved();
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ nodes, edges }));
    return;
  }
  await pretty.heading('Knowledge Graph');
  for (const { id, content } of nodes) await pretty.plain(`  • ${id}: ${content}`);
  for (const { source, type, target } of edges) await pretty.plain(`  ${source} ${type} ${target}`);
  await pretty.info(`Total: ${nodes.length} documents, ${edges.length} relations`);
}

async function showInfo(outputFormat: string): Promise<void> {
  const info = {
    feature: 'Graph RAG',
    description: 'Graph-based retrieval augmented generation for complex knowledge queries',
    capabilities: [
      'Keep documents and the relations between them in one graph',
      'Find documents by words, or by meaning with an embedding function',
      'Follow relations to documents that do not share a word with the question',
      'Use the graph as the knowledge of an agent'
    ],
    sdkUsage: `
import { Agent, createGraphRAG } from 'praisonai';

const graph = createGraphRAG();
await graph.addDocument({ id: 'ts', content: 'TypeScript is a typed superset of JavaScript' });
await graph.addDocument({ id: 'js', content: 'JavaScript is a language for the web' });
graph.addRelationship('ts', 'js', 'extends');

const agent = new Agent({ instructions: 'Answer from the graph.', knowledge: graph });
await agent.chat('What does TypeScript extend?');
`
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(info));
  } else {
    await pretty.heading('Graph RAG');
    await pretty.plain(info.description);
    await pretty.newline();
    await pretty.plain('Capabilities:');
    for (const cap of info.capabilities) {
      await pretty.plain(`  • ${cap}`);
    }
    await pretty.newline();
    await pretty.dim('In a program:');
    await pretty.plain(info.sdkUsage);
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'graph-rag',
    description: 'Graph-based retrieval augmented generation',
    subcommands: [
      { name: 'add <id> <text>', description: 'Add a document to the graph' },
      { name: 'relate <a> <type> <b>', description: 'Say how two documents relate' },
      { name: 'search <query>', description: 'Find documents and those they lead to' },
      { name: 'list', description: 'Show the whole graph' },
      { name: 'info', description: 'Show Graph RAG feature information' },
      { name: 'help', description: 'Show this help' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Graph RAG Command');
    await pretty.plain(help.description);
    await pretty.newline();
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(24)} ${cmd.description}`);
    }
  }
}

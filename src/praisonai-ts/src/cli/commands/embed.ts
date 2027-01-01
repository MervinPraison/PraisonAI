/**
 * Embed Command - Generate embeddings: OpenAI, Mistral and Voyage with the built-in client, others with the AI SDK
 * 
 * Subcommands:
 * - text: Embed a single text or multiple texts
 * - file: Embed contents of a file
 * - query: Find similar texts using embeddings
 */

import { outputJson, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { EXIT_CODES } from '../spec/cli-spec';
import { ERROR_CODES, exitMissingArg, exitWithError } from '../output/errors';
import type { EmbeddingBatchResult } from '../../llm/embeddings';

// Simple success formatter for embed command
function formatEmbedSuccess(data: any, meta?: any): { success: true; data: any; meta?: any } {
  return {
    success: true as const,
    data,
    meta,
  };
}

async function failEmbedCommand(outputFormat: string, label: string, error: any): Promise<never> {
  if (outputFormat === 'json') outputJson(formatError(ERROR_CODES.UNKNOWN, error.message));
  else await pretty.error(`${label}: ${error.message}`);
  process.exit(EXIT_CODES.RUNTIME_ERROR);
}

async function printEmbedMeta(lines: Array<string | false | undefined>): Promise<void> {
  for (const line of lines) if (line) await pretty.info(line);
}
import * as fs from 'fs';
import * as path from 'path';

export interface EmbedOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  model?: string;
  provider?: string;
  backend?: 'ai-sdk' | 'native' | 'auto';
  dimensions?: number;
  file?: string;
  save?: string;
}

export async function execute(args: string[], options: EmbedOptions): Promise<void> {
  const subcommand = args[0] || 'text';
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  switch (subcommand) {
    case 'text':
      await textCommand(args.slice(1), options, outputFormat);
      break;
    case 'file':
      await fileCommand(args.slice(1), options, outputFormat);
      break;
    case 'query':
      await queryCommand(args.slice(1), options, outputFormat);
      break;
    case 'models':
      await modelsCommand(args.slice(1), options, outputFormat);
      break;
    default:
      // If no subcommand, treat args[0] as text to embed
      if (args[0] && !['text', 'file', 'query', 'models'].includes(args[0])) {
        await textCommand(args, options, outputFormat);
      } else {
        return exitWithError(outputFormat, `Unknown subcommand: ${subcommand}`, {
          code: ERROR_CODES.INVALID_ARGS,
          exitCode: EXIT_CODES.INVALID_ARGUMENTS,
          hint: () => pretty.info('Available subcommands: text, file, query, models'),
        });
      }
  }
}

/**
 * Embed text(s)
 */
async function textCommand(args: string[], options: EmbedOptions, outputFormat: string): Promise<void> {
  const texts = args.filter(a => !a.startsWith('-'));
  
  if (texts.length === 0) {
    return exitMissingArg(outputFormat, 'Please provide text to embed',
      () => pretty.info('Usage: praisonai-ts embed text "Hello world"'));
  }

  try {
    const { embed, embedMany } = await import('../../llm');
    
    const startTime = Date.now();
    const asked = { model: options.model, provider: options.provider, backend: options.backend };
    let result: EmbeddingBatchResult;
    
    if (texts.length === 1) {
      const { embedding, ...rest } = await embed(texts[0], asked);
      result = { embeddings: [embedding], ...rest };
    } else {
      result = await embedMany(texts, asked);
    }
    const { model, backend } = result;
    
    const duration = Date.now() - startTime;
    
    // Save to file if requested
    if (options.save) {
      const saveData = {
        texts,
        embeddings: result.embeddings,
        model,
        backend,
        timestamp: new Date().toISOString(),
      };
      fs.writeFileSync(options.save, JSON.stringify(saveData, null, 2));
    }
    
    if (outputFormat === 'json') {
      outputJson(formatEmbedSuccess({
        texts,
        embeddings: result.embeddings,
        dimensions: result.embeddings[0]?.length || 0,
        count: result.embeddings.length,
      }, {
        model,
        backend,
        duration_ms: duration,
        tokens: result.usage?.tokens,
        saved_to: options.save,
      }));
    } else {
      await pretty.success(`Embedded ${texts.length} text(s)`);
      await printEmbedMeta([
        `Model: ${model}`, `Backend: ${backend === 'ai-sdk' ? 'AI SDK' : 'Native'}`,
        `Dimensions: ${result.embeddings[0]?.length || 0}`, `Duration: ${duration}ms`,
        result.usage?.tokens ? `Tokens: ${result.usage.tokens}` : false,
        options.save && `Saved to: ${options.save}`,
      ]);
      if (options.verbose) {
        console.log('\nEmbeddings (first 5 values each):');
        result.embeddings.forEach((emb, i) => {
          console.log(`  [${i}]: [${emb.slice(0, 5).join(', ')}...]`);
        });
      }
    }
  } catch (error: any) {
    return failEmbedCommand(outputFormat, 'Embedding failed', error);
  }
}

/**
 * Embed file contents
 */
async function fileCommand(args: string[], options: EmbedOptions, outputFormat: string): Promise<void> {
  const filePath = args[0];
  
  if (!filePath) {
    return exitMissingArg(outputFormat, 'Please provide a file path',
      () => pretty.info('Usage: praisonai-ts embed file ./document.txt'));
  }

  try {
    const absolutePath = path.resolve(filePath);
    
    if (!fs.existsSync(absolutePath)) {
      throw new Error(`File not found: ${absolutePath}`);
    }
    
    const content = fs.readFileSync(absolutePath, 'utf-8');
    const { embed } = await import('../../llm');
    
    const startTime = Date.now();
    const result = await embed(content, { model: options.model, provider: options.provider, backend: options.backend });
    const { model, backend } = result;
    
    const duration = Date.now() - startTime;
    
    // Save to file if requested
    if (options.save) {
      const saveData = {
        file: absolutePath,
        embedding: result.embedding,
        // As `embed text --save` writes them, for `embed query --file`.
        texts: [content],
        embeddings: [result.embedding],
        model,
        backend,
        timestamp: new Date().toISOString(),
      };
      fs.writeFileSync(options.save, JSON.stringify(saveData, null, 2));
    }
    
    if (outputFormat === 'json') {
      outputJson(formatEmbedSuccess({
        file: absolutePath,
        embedding: result.embedding,
        dimensions: result.embedding.length,
        content_length: content.length,
      }, {
        model,
        backend,
        duration_ms: duration,
        tokens: result.usage?.tokens,
        saved_to: options.save,
      }));
    } else {
      await pretty.success(`Embedded file: ${filePath}`);
      await printEmbedMeta([
        `Model: ${model}`, `Backend: ${backend === 'ai-sdk' ? 'AI SDK' : 'Native'}`,
        `Dimensions: ${result.embedding.length}`, `Content length: ${content.length} chars`,
        `Duration: ${duration}ms`, options.save && `Saved to: ${options.save}`,
      ]);
    }
  } catch (error: any) {
    return failEmbedCommand(outputFormat, 'Embedding failed', error);
  }
}

/**
 * Query similar texts
 */
async function queryCommand(args: string[], options: EmbedOptions, outputFormat: string): Promise<void> {
  const query = args[0];
  const dataFile = options.file;
  
  if (!query) {
    return exitMissingArg(outputFormat, 'Please provide a query',
      () => pretty.info('Usage: praisonai-ts embed query "search text" --file embeddings.json'));
  }
  
  if (!dataFile) {
    return exitMissingArg(outputFormat, 'Please provide --file with embeddings data');
  }

  try {
    const { embed, cosineSimilarity } = await import('../../llm');
    
    // Load embeddings data
    const data = JSON.parse(fs.readFileSync(dataFile, 'utf-8'));
    const embeddings: number[][] = data.embeddings || (data.embedding ? [data.embedding] : []);
    const texts: string[] = data.texts || (data.file ? [data.file] : []);
    
    if (embeddings.length === 0) {
      throw new Error('No embeddings found in data file');
    }
    
    // Embed the query with the model that made the file, which names its own provider
    const asked = !options.model && data.model ? { model: data.model } : { model: options.model, provider: options.provider };
    const queryResult = await embed(query, { ...asked, backend: options.backend });
    
    // Calculate similarities
    const similarities = embeddings.map((emb, i) => ({
      index: i,
      text: texts[i] || `[${i}]`,
      score: cosineSimilarity(queryResult.embedding, emb),
    }));
    
    // Sort by similarity (descending)
    similarities.sort((a, b) => b.score - a.score);
    
    // Take top 5
    const topResults = similarities.slice(0, 5);
    
    if (outputFormat === 'json') {
      outputJson(formatEmbedSuccess({
        query,
        results: topResults,
      }, {
        model: queryResult.model,
        total_embeddings: embeddings.length,
      }));
    } else {
      await pretty.success(`Query: "${query}"`);
      console.log('\nTop results:');
      topResults.forEach((r, i) => {
        console.log(`  ${i + 1}. [${(r.score * 100).toFixed(1)}%] ${r.text.substring(0, 80)}${r.text.length > 80 ? '...' : ''}`);
      });
    }
  } catch (error: any) {
    return failEmbedCommand(outputFormat, 'Query failed', error);
  }
}

/**
 * List available embedding models
 */
async function modelsCommand(args: string[], options: EmbedOptions, outputFormat: string): Promise<void> {
  const models = [
    { provider: 'openai', model: 'text-embedding-3-small', dimensions: 1536, description: 'Fast, cost-effective' },
    { provider: 'openai', model: 'text-embedding-3-large', dimensions: 3072, description: 'Higher quality' },
    { provider: 'openai', model: 'text-embedding-ada-002', dimensions: 1536, description: 'Legacy model' },
    { provider: 'google', model: 'gemini-embedding-2', dimensions: 3072, description: 'Google, latest' },
    { provider: 'google', model: 'gemini-embedding-001', dimensions: 3072, description: 'Google, text only' },
    { provider: 'cohere', model: 'embed-english-v3.0', dimensions: 1024, description: 'Cohere English' },
    { provider: 'cohere', model: 'embed-multilingual-v3.0', dimensions: 1024, description: 'Cohere Multilingual' },
    { provider: 'mistral', model: 'mistral-embed', dimensions: 1024, description: 'Mistral' },
    { provider: 'voyage', model: 'voyage-4', dimensions: 1024, description: 'Voyage, latest' },
    { provider: 'voyage', model: 'voyage-3', dimensions: 1024, description: 'Voyage, for --provider anthropic' },
  ];
  
  if (outputFormat === 'json') {
    outputJson(formatEmbedSuccess({ models }));
  } else {
    await pretty.success('Available Embedding Models');
    console.log('');
    console.log('Provider    Model                      Dimensions  Description');
    console.log('─'.repeat(75));
    models.forEach(m => {
      console.log(`${m.provider.padEnd(12)}${m.model.padEnd(27)}${String(m.dimensions).padEnd(12)}${m.description}`);
    });
    console.log('');
    await pretty.info('Usage: praisonai-ts embed text "Hello" --model openai/text-embedding-3-small');
  }
}

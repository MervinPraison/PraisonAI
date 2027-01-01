/**
 * Query Rewrite command - Rewrite queries for better search results
 */

import { createQueryRewriterAgent } from '../../agent/query-rewriter';
import { resolveConfig } from '../config/resolve';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitMissingArg, handleCommandError } from '../output/errors';

export interface QueryRewriteOptions {
  model?: string;
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  strategy?: string;
  count?: number;
}

export async function execute(args: string[], options: QueryRewriteOptions): Promise<void> {
  const query = args.join(' ');
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');
  const config = resolveConfig(options);

  if (!query) {
    return exitMissingArg(outputFormat, 'Please provide a query to rewrite',
      () => pretty.dim('Usage: praisonai-ts query-rewrite "your search query"'));
  }

  const startTime = Date.now();

  try {
    if (outputFormat !== 'json') {
      await pretty.info(`Rewriting query: "${query}"`);
    }

    const agent = createQueryRewriterAgent({
      llm: config.model,
      verbose: options.verbose && outputFormat !== 'json',
      defaultStrategy: options.strategy as any
    });

    const result = await agent.rewrite(query, { numQueries: options.count });

    const duration = Date.now() - startTime;

    if (outputFormat === 'json') {
      outputJson(formatSuccess({
        originalQuery: query,
        rewrittenQueries: result.rewritten,
        strategy: result.strategy,
        confidence: result.confidence,
        stepBackQuestion: result.stepBackQuestion,
        hypotheticalDocument: result.hypotheticalDocument
      }, {
        duration_ms: duration,
        model: config.model
      }));
    } else {
      await pretty.heading('Rewritten Queries');
      for (let i = 0; i < result.rewritten.length; i++) {
        await pretty.plain(`  ${i + 1}. ${result.rewritten[i]}`);
      }
      if (result.stepBackQuestion) await pretty.plain(`  Step back: ${result.stepBackQuestion}`);
      await pretty.newline();
      await pretty.dim(`Strategy: ${result.strategy}`);
      await pretty.success(`Completed in ${duration}ms`);
    }
  } catch (error) {
    await handleCommandError(outputFormat, error);
  }
}

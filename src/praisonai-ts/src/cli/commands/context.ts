/**
 * Context command - Manage context windows
 */

import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitMissingArg, exitWithError, handleCommandError } from '../output/errors';
import { cliPath, readJson, updateJson } from '../runtime/local-store';
import { resolveConfig } from '../config/resolve';
import { randomUUID } from '../../utils/uuid';
import type { OptimizationStrategy } from '../../context/optimizer';

/** The strategies that work without a summarizer function. */
const STRATEGIES = ['truncate-old', 'truncate-low-priority', 'deduplicate', 'compress'];

export interface ContextOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  maxMessages?: unknown;
  budget?: number;
  priority?: number;
  target?: number;
  strategy?: string;
  model?: string;
  profile?: string;
  config?: string;
}

interface SavedContext {
  budget: number;
  items: Array<{ id: string; role: 'user' | 'assistant'; content: string; priority: number; timestamp: number }>;
}

const DEFAULT_BUDGET = 4000;
const file = () => cliPath('context.json');
const tokensOf = (text: string) => Math.ceil(text.length / 4);
const load = () => readJson<SavedContext | null>(file(), null);
const change = <R>(edit: (context: SavedContext) => R) =>
  updateJson<SavedContext, R>(file(), { budget: DEFAULT_BUDGET, items: [] }, edit);
const newItem = (role: 'user' | 'assistant', content: string, priority: number) =>
  ({ id: randomUUID(), role, content, priority, timestamp: Date.now() });

/** The value of a numeric flag, or its default. */
function numberOption(value: unknown, name: string, fallback: number, max = Number.MAX_SAFE_INTEGER): number {
  if (value === undefined) return fallback;
  const number = Number(value);
  if (value === true || !Number.isFinite(number) || number < 0 || number > max) {
    throw new Error(`--${name} needs a number${max === Number.MAX_SAFE_INTEGER ? '' : ` from 0 to ${max}`}`);
  }
  return number;
}

export async function execute(args: string[], options: ContextOptions): Promise<void> {
  const action = args[0] || 'help';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'create':
        await createContext(options, outputFormat);
        break;
      case 'add':
        await addContent(actionArgs, options, outputFormat);
        break;
      case 'stats':
        await showStats(outputFormat);
        break;
      case 'budget':
        await manageBudget(options, outputFormat);
        break;
      case 'optimize':
        await optimizeContext(options, outputFormat);
        break;
      case 'build':
        await buildContext(outputFormat);
        break;
      case 'clear':
        await clearContext(outputFormat);
        break;
      case 'chat':
        await chatWithContext(actionArgs, options, outputFormat);
        break;
      case 'summarize':
        await summarizeText(actionArgs, options, outputFormat);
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

async function createContext(options: ContextOptions, outputFormat: string): Promise<void> {
  const budget = numberOption(options.budget, 'budget', DEFAULT_BUDGET);
  await change((context) => { Object.assign(context, { budget, items: [] }); });

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ created: true, budget }));
  } else {
    await pretty.success(`Context created with budget: ${budget} tokens`);
  }
}

async function addContent(args: string[], options: ContextOptions, outputFormat: string): Promise<void> {
  const content = args.join(' ');
  if (!content) await exitMissingArg(outputFormat, 'Please provide content to add');
  const priority = numberOption(options.priority, 'priority', 0.5, 1);
  await change((context) => { context.items.push(newItem('user', content, priority)); });

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ added: true, priority, tokenEstimate: tokensOf(content) }));
  } else {
    await pretty.success(`Added content with priority ${priority}`);
  }
}

/** The saved context, or a message that there is none. */
async function requireContext(outputFormat: string): Promise<SavedContext> {
  return load() ?? exitWithError(outputFormat, 'No context yet. Run: praisonai-ts context create');
}

async function showStats(outputFormat: string): Promise<void> {
  const { items, budget } = await requireContext(outputFormat);
  const stats = {
    itemCount: items.length,
    tokenCount: items.reduce((sum, { content }) => sum + tokensOf(content), 0),
    maxTokens: budget
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(stats));
  } else {
    await pretty.heading('Context Stats');
    await pretty.plain(`  Items: ${stats.itemCount}`);
    await pretty.plain(`  Tokens: ${stats.tokenCount}/${stats.maxTokens}`);
  }
}

async function manageBudget(options: ContextOptions, outputFormat: string): Promise<void> {
  const saved = load()?.budget ?? DEFAULT_BUDGET;
  const budget = numberOption(options.budget, 'budget', saved);
  if (budget !== saved) await change((context) => { context.budget = budget; });

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ budget }));
  } else {
    await pretty.heading('Budget Configuration');
    await pretty.plain(`  Total: ${budget} tokens`);
  }
}

async function optimizeContext(options: ContextOptions, outputFormat: string): Promise<void> {
  const context = await requireContext(outputFormat);
  const target = numberOption(options.target, 'target', context.budget);
  const strategy = options.strategy || 'truncate-low-priority';
  if (!STRATEGIES.includes(strategy)) throw new Error(`Unknown strategy: ${strategy}. Use one of: ${STRATEGIES.join(', ')}`);

  const { ContextOptimizer } = await import('../../context');
  const result = await new ContextOptimizer({ targetTokens: target, strategies: [strategy as OptimizationStrategy] })
    .optimize(context.items.map((item) => ({ ...item })));
  const kept = new Map(result.optimized.map((item) => [item.id, item.content]));
  await change((saved) => {
    saved.items = saved.items
      .filter(({ id }) => kept.has(id) || !context.items.some((item) => item.id === id))
      .map((item) => ({ ...item, content: kept.get(item.id) ?? item.content }));
  });

  const { tokensSaved } = result;
  const removed = context.items.length - kept.size;
  if (outputFormat === 'json') {
    outputJson(formatSuccess({ optimized: true, target, strategy, removed, tokensSaved }));
  } else {
    await pretty.success(`Context optimized with ${strategy} (target: ${target} tokens): ${removed} items and ${tokensSaved} tokens removed`);
  }
}

async function buildContext(outputFormat: string): Promise<void> {
  const { items } = await requireContext(outputFormat);
  const built = items.map(({ role, content }) => `${role}: ${content}`).join('\n\n');

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ context: built, length: built.length }));
  } else {
    console.log(built);
  }
}

async function clearContext(outputFormat: string): Promise<void> {
  const removed = load() ? await change((context) => context.items.splice(0).length) : 0;

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ cleared: true, removed }));
  } else {
    await pretty.success(`Context cleared: ${removed} items removed`);
  }
}

/** Ask with the saved context as the conversation so far, and add both messages to it. */
async function chatWithContext(args: string[], options: ContextOptions, outputFormat: string): Promise<void> {
  const message = args.join(' ');
  if (!message) await exitMissingArg(outputFormat, 'Please provide a message');
  const items = load()?.items ?? [];
  const limit = numberOption(options.maxMessages, 'max-messages', items.length);
  const messages = items.slice(Math.max(0, items.length - limit)).map(({ role, content }) => ({ role, content }));
  const response = await complete([...messages, { role: 'user', content: message }], options);
  await change((context) => { context.items.push(newItem('user', message, 0.8), newItem('assistant', response, 0.7)); });

  if (outputFormat === 'json') outputJson(formatSuccess({ response }));
  else console.log(response);
}

async function summarizeText(args: string[], options: ContextOptions, outputFormat: string): Promise<void> {
  const text = args.join(' ');
  if (!text) await exitMissingArg(outputFormat, 'Please provide text to summarize');
  const summary = await complete([{ role: 'user', content: `Summarize this text in a few sentences:\n\n${text}` }], options);

  if (outputFormat === 'json') outputJson(formatSuccess({ summary }));
  else console.log(summary);
}

async function complete(messages: Array<{ role: 'user' | 'assistant'; content: string }>, options: ContextOptions): Promise<string> {
  const { resolveBackend } = await import('../../llm/backend-resolver');
  const { model } = resolveConfig({ configPath: options.config, profile: options.profile, model: options.model });
  const { provider } = await resolveBackend(model);
  return (await provider.generateText({ messages })).text;
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'context',
    subcommands: [
      { name: 'create', description: 'Create context manager', options: ['--budget'] },
      { name: 'add <content>', description: 'Add content', options: ['--priority'] },
      { name: 'stats', description: 'Show context stats' },
      { name: 'budget', description: 'Manage token budget' },
      { name: 'optimize', description: 'Optimize context', options: ['--target', '--strategy'] },
      { name: 'build', description: 'Build context string' },
      { name: 'clear', description: 'Clear context' },
      { name: 'chat <message>', description: 'Ask the model with the saved context' },
      { name: 'summarize <text>', description: 'Summarize a text' },
      { name: 'help', description: 'Show this help' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('Context Command');
    await pretty.plain('Manage Agent context windows\n');
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(25)} ${cmd.description}`);
    }
  }
}

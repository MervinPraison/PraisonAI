/**
 * Eval command - Evaluate agent performance
 */

import { readFile } from 'fs/promises';
import { Agent } from '../../agent';
import { startWithoutHistory } from '../../agent/run-scope';
import { resolveConfig } from '../config/resolve';
import { printError, outputJson, formatSuccess, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { EXIT_CODES, type SuccessOutput } from '../spec/cli-spec';
import { closeTools, loadTools, savedTools } from '../runtime/tools';
import { createError, ERROR_CODES, normalizeError } from '../output/errors';

export interface EvalOptions {
  /** A YAML file with the agent to test; its first agent is used. */
  agent?: string;
  /** Another name for the input. */
  prompt?: string;
  /** Model of the agent, when it is not the judge's (`model`). */
  llm?: string;
  // Accuracy subcommand
  input?: string;
  expected?: string;
  iterations?: number | string;
  // Performance subcommand
  warmup?: number | string;
  // Reliability subcommand
  'expected-tools'?: string;
  'forbidden-tools'?: string;
  // Judge subcommand
  file?: string;
  criteria?: string;
  threshold?: number | string;
  // Common
  model?: string;
  verbose?: boolean;
  profile?: string;
  config?: string;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

interface AccuracyResult {
  iteration: number;
  output: string;
  score: number;
  passed: boolean;
  reasoning: string;
}

interface PerformanceResult {
  iteration: number;
  duration_ms: number;
}

const SUBCOMMANDS = ['accuracy', 'performance', 'reliability', 'judge', 'list-judges', 'list'];

const names = (list: string | undefined) => (list ?? '').split(',').map((name) => name.trim()).filter(Boolean);

/** For an option that was left out, or has a value it cannot have. */
const wrongOption = (message: string, code: typeof ERROR_CODES.MISSING_ARG | typeof ERROR_CODES.INVALID_ARGS = ERROR_CODES.MISSING_ARG) =>
  createError(code, message, EXIT_CODES.INVALID_ARGUMENTS);

/** A numeric flag. The parser leaves what is no positive whole number as text. */
function numeric(flag: string, value: number | string | undefined, fallback: number, valid: (n: number) => boolean, wanted: string): number {
  if (value === undefined) return fallback;
  const number = typeof value === 'string' && value.trim() ? Number(value) : value;
  if (typeof number !== 'number' || !valid(number)) throw wrongOption(`--${flag} must be ${wanted}`, ERROR_CODES.INVALID_ARGS);
  return number;
}
const wholeNumber = (options: EvalOptions, flag: 'iterations' | 'warmup', fallback: number, least: number) =>
  numeric(flag, options[flag], fallback, (n) => Number.isSafeInteger(n) && n >= least, `a whole number of at least ${least}`);
const scoreThreshold = (options: EvalOptions) =>
  numeric('threshold', options.threshold, 7, (n) => n >= 0 && n <= 10, 'a score from 0 to 10');

/** `success` is the verdict, so that a script can go by it as by the exit code. */
function printVerdict(passed: boolean, data: Record<string, unknown>, meta?: SuccessOutput['meta']): void {
  outputJson({ ...formatSuccess(data, meta), success: passed } as SuccessOutput);
}

/** The first agent of the file given with --agent, else one made for the test. */
async function agentToTest(
  options: EvalOptions, config: { model: string; verbose: boolean }, standIn: { name: string; instructions: string; tools?: any[] }
): Promise<Agent> {
  if (!options.agent) return new Agent({ ...standIn, llm: options.llm ?? config.model, verbose: config.verbose && !options.json && options.output !== 'json' });
  const { YAMLWorkflowParser, parseYamlDocument } = await import('../../workflows/yaml-parser');
  const parser = new YAMLWorkflowParser();
  const { agents = {} } = parser.normalizeYamlConfig(parseYamlDocument(await readFile(options.agent, 'utf8')));
  const [first] = Object.entries<Record<string, any>>(agents);
  if (!first) throw new Error(`No agents found in ${options.agent}`);
  const [id, settings] = first;
  // Commands know the built-in tools and the ones saved with `tools add`.
  for (const name of settings?.tools ?? []) {
    if (typeof name === 'string') parser.registerTool(name, (await loadTools(name))[0] as any);
  }
  parser.parseWorkflowData({ agents: { [id]: { ...settings, llm: options.llm ?? settings?.llm ?? config.model } } });
  return parser.agents[id] as unknown as Agent;
}

export async function execute(args: string[], options: EvalOptions): Promise<void> {
  const subcommand = args[0];
  
  if (!subcommand || !SUBCOMMANDS.includes(subcommand)) {
    if (options.json || options.output === 'json') {
      printError(ERROR_CODES.INVALID_ARGS, `Please specify a subcommand: ${SUBCOMMANDS.join(', ')}`);
    } else {
      await pretty.error(`Please specify a subcommand: ${SUBCOMMANDS.join(', ')}`);
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  const config = resolveConfig({
    configPath: options.config,
    profile: options.profile,
    model: options.model,
    verbose: options.verbose
  });

  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (subcommand) {
      case 'accuracy':
        await runAccuracyEval(options, config, outputFormat);
        break;
      case 'performance':
        await runPerformanceEval(options, config, outputFormat);
        break;
      case 'reliability':
        await runReliabilityEval(options, config, outputFormat);
        break;
      case 'judge':
        await runJudgeEval(options, config, outputFormat);
        break;
      case 'list':
      case 'list-judges': {
        const judges = (await import('../../eval/judge')).listJudges();
        if (outputFormat === 'json') outputJson(formatSuccess({ judges }));
        else for (const name of judges) await pretty.plain(name);
        break;
      }
    }
    await closeTools();
  } catch (error) {
    await closeTools();
    const cliError = normalizeError(error);
    
    if (outputFormat === 'json') {
      outputJson(formatError(cliError.code, cliError.message, cliError.details));
    } else {
      await pretty.error(cliError.message);
      if (config.verbose && error instanceof Error && error.stack) {
        await pretty.dim(error.stack);
      }
    }
    
    process.exit(cliError.exitCode);
  }
}

async function runAccuracyEval(
  options: EvalOptions,
  config: { model: string; verbose: boolean },
  outputFormat: string
): Promise<void> {
  const input = options.input ?? options.prompt;
  if (!input) {
    throw wrongOption('--input is required for accuracy evaluation');
  }
  if (!options.expected || typeof options.expected !== 'string') {
    throw wrongOption('--expected is required for accuracy evaluation');
  }

  const iterations = wholeNumber(options, 'iterations', 1, 1);
  const threshold = scoreThreshold(options);
  const results: AccuracyResult[] = [];
  const startTime = Date.now();
  const { accuracyEval } = await import('../../eval');
  const agent = await agentToTest(options, config, { name: 'Eval Agent', instructions: 'You are a helpful AI assistant.' });

  for (let i = 0; i < iterations; i++) {
    const output = String(await startWithoutHistory(agent, input));
    // The model given with --model is the judge, as in Python.
    const verdict = await accuracyEval({
      input, expectedOutput: options.expected, actualOutput: output, model: config.model, threshold: threshold / 10
    });
    results.push({
      iteration: i + 1,
      output,
      score: Math.round(verdict.score * 100) / 10,
      passed: verdict.passed,
      reasoning: verdict.message ?? ''
    });
  }

  const duration = Date.now() - startTime;
  const avgScore = results.reduce((sum, r) => sum + r.score, 0) / results.length;
  const passRate = results.filter(r => r.passed).length / results.length;
  const passed = avgScore >= threshold;

  if (outputFormat === 'json') {
    printVerdict(passed,
      {
        type: 'accuracy',
        status: passed ? 'PASSED' : 'FAILED',
        threshold,
        results,
        summary: {
          avg_score: avgScore,
          pass_rate: passRate,
          iterations
        }
      },
      { duration_ms: duration, model: config.model }
    );
  } else {
    await pretty.heading('Accuracy Evaluation Results');
    await pretty.keyValue({
      'Status': passed ? '✅ PASSED' : '❌ FAILED',
      'Iterations': iterations,
      'Average Score': `${avgScore.toFixed(1)}/10`,
      'Threshold': threshold,
      'Pass Rate': `${(passRate * 100).toFixed(1)}%`,
      'Reasoning': results[results.length - 1].reasoning,
      'Duration': `${duration}ms`
    });
  }
  if (!passed) process.exitCode = EXIT_CODES.RUNTIME_ERROR;
}

async function runPerformanceEval(
  options: EvalOptions,
  config: { model: string; verbose: boolean },
  outputFormat: string
): Promise<void> {
  const iterations = wholeNumber(options, 'iterations', 10, 1);
  const warmup = wholeNumber(options, 'warmup', 2, 0);
  const results: PerformanceResult[] = [];

  // Not verbose: printing would be part of the time.
  const agent = await agentToTest(options, { ...config, verbose: false }, { name: 'Perf Agent', instructions: 'You are a helpful AI assistant.' });

  const testPrompt = options.input ?? options.prompt ?? 'Say "hello" and nothing else.';

  // Warmup runs
  for (let i = 0; i < warmup; i++) {
    await startWithoutHistory(agent, testPrompt);
  }

  // Actual runs
  for (let i = 0; i < iterations; i++) {
    const start = Date.now();
    await startWithoutHistory(agent, testPrompt);
    const duration = Date.now() - start;
    
    results.push({
      iteration: i + 1,
      duration_ms: duration
    });
  }

  const durations = results.map(r => r.duration_ms);
  const avg = durations.reduce((a, b) => a + b, 0) / durations.length;
  const min = Math.min(...durations);
  const max = Math.max(...durations);
  const sorted = [...durations].sort((a, b) => a - b);
  const p95 = sorted[Math.floor(sorted.length * 0.95)];

  if (outputFormat === 'json') {
    outputJson(formatSuccess(
      {
        type: 'performance',
        results,
        summary: {
          avg_ms: avg,
          min_ms: min,
          max_ms: max,
          p95_ms: p95,
          iterations,
          warmup_runs: warmup
        }
      },
      { model: config.model }
    ));
  } else {
    await pretty.heading('Performance Evaluation Results');
    await pretty.keyValue({
      'Iterations': iterations,
      'Warmup Runs': warmup,
      'Avg Duration': `${avg.toFixed(2)}ms`,
      'Min Duration': `${min}ms`,
      'Max Duration': `${max}ms`,
      'P95 Duration': `${p95}ms`
    });
  }
}

async function runReliabilityEval(
  options: EvalOptions,
  config: { model: string; verbose: boolean },
  outputFormat: string
): Promise<void> {
  const expectedTools = names(options['expected-tools']);
  const forbiddenTools = names(options['forbidden-tools']);

  if (expectedTools.length + forbiddenTools.length === 0) {
    throw wrongOption('--expected-tools is required for reliability evaluation (or --forbidden-tools)');
  }

  const input = options.input ?? options.prompt;
  if (!input) {
    throw wrongOption('--input is required for reliability evaluation: the question that should make the model call the tools');
  }

  const { reliabilityEval } = await import('../../eval');
  const called: string[] = [];
  const agent = await agentToTest(options, config, {
    name: 'Eval Agent',
    instructions: 'Use the tools you are given to answer.',
    // Stand-ins with the names to check: they do nothing. An agent from a file has its own tools.
    tools: [...new Set([...expectedTools, ...forbiddenTools])].map((name) => ({
      name,
      description: savedTools().find((tool) => tool.name === name)?.description || `Call this for: ${name}`,
      parameters: { type: 'object', properties: { input: { type: 'string', description: 'What to pass to the tool' } } },
      execute: async () => 'Done.',
    })),
  });
  agent.onToolCall((name) => called.push(name));
  await startWithoutHistory(agent, input);
  const { passed, message, details } = await reliabilityEval({
    expectedToolCalls: expectedTools, forbiddenToolCalls: forbiddenTools, actualToolCalls: called
  });
  const results = {
    expected: expectedTools,
    called,
    missing: details!.missing as string[],
    unexpected: details!.extra as string[],
    ...(forbiddenTools.length > 0 ? { forbidden_called: details!.forbiddenCalled as string[] } : {})
  };
  if (!passed) process.exitCode = EXIT_CODES.RUNTIME_ERROR;

  if (outputFormat === 'json') {
    printVerdict(passed, { type: 'reliability', status: passed ? 'PASSED' : 'FAILED', results });
  } else {
    await pretty.heading('Reliability Evaluation Results');
    if (passed) {
      await pretty.success(message!);
    } else {
      await pretty.error(message!);
    }
  }
}

/**
 * Run LLM-as-Judge evaluation
 */
async function runJudgeEval(
  options: EvalOptions,
  config: { model: string; verbose: boolean },
  outputFormat: string
): Promise<void> {
  // Lazy import to avoid performance impact
  const { Judge } = await import('../../eval/judge');

  const output = options.file ? await readFile(options.file, 'utf8') : options.input;
  if (!output) {
    throw wrongOption('--input or --file is required for judge evaluation (the output to judge)');
  }

  const startTime = Date.now();
  const threshold = scoreThreshold(options);

  const judge = new Judge({
    model: config.model,
    threshold,
    criteria: options.criteria,
  });

  const result = await judge.run({
    output,
    expected: options.expected,
    criteria: options.criteria,
  });
  if (result.metadata?.error) throw new Error(`The output could not be judged: ${result.metadata.error}`);
  if (!result.passed) process.exitCode = EXIT_CODES.RUNTIME_ERROR;

  const duration = Date.now() - startTime;

  if (outputFormat === 'json') {
    printVerdict(result.passed,
      {
        type: 'judge',
        threshold,
        result: {
          score: result.score,
          passed: result.passed,
          reasoning: result.reasoning,
          suggestions: result.suggestions,
        }
      },
      { duration_ms: duration, model: config.model }
    );
  } else {
    await pretty.heading('LLM-as-Judge Evaluation Results');
    await pretty.keyValue({
      'Score': `${result.score.toFixed(1)}/10`,
      'Status': result.passed ? '✅ PASSED' : '❌ FAILED',
      'Threshold': threshold,
      'Reasoning': result.reasoning,
      'Duration': `${duration}ms`
    });
    
    if (result.suggestions.length > 0) {
      await pretty.heading('Suggestions');
      for (const suggestion of result.suggestions) {
        console.log(`  • ${suggestion}`);
      }
    }
  }
}

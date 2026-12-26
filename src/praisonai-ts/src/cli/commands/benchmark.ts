/**
 * Benchmark Command - Performance benchmarks for AI SDK vs Native backends
 * 
 * Measures:
 * - Import time (cold start)
 * - Memory usage
 * - First-call latency
 * - Streaming throughput
 * - Embedding throughput
 */

import { outputJson, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { ERROR_CODES, exitWithError } from '../output/errors';
import { FALLBACK_DEFAULT_MODEL } from '../../llm/default-model';
import type { LLMProvider } from '../../llm/providers/types';
import { nodeRequire } from '../../utils/node-require';

export interface BenchmarkOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  iterations?: number;
  backend?: 'ai-sdk' | 'native' | 'both';
  real?: boolean;
}

interface BenchmarkResult {
  name: string;
  iterations: number;
  mean: number;
  min: number;
  max: number;
  p95: number;
  stdDev: number;
  unit: string;
}

interface BenchmarkReport {
  timestamp: string;
  results: BenchmarkResult[];
  comparison?: {
    aiSdk: BenchmarkResult;
    native: BenchmarkResult;
    difference: number;
    winner: string;
  }[];
}

const EXIT_CODES = {
  SUCCESS: 0,
  GENERAL_ERROR: 1,
  INVALID_ARGS: 2,
} as const;

function formatBenchmarkSuccess(data: any, meta?: any): { success: true; data: any; meta?: any } {
  return {
    success: true as const,
    data,
    meta,
  };
}

function calculateStats(values: number[]): { mean: number; min: number; max: number; p95: number; stdDev: number } {
  if (values.length === 0) return { mean: 0, min: 0, max: 0, p95: 0, stdDev: 0 };
  
  const sorted = [...values].sort((a, b) => a - b);
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const min = sorted[0];
  const max = sorted[sorted.length - 1];
  const p95Index = Math.floor(sorted.length * 0.95);
  const p95 = sorted[p95Index] || max;
  
  const squaredDiffs = values.map(v => Math.pow(v - mean, 2));
  const avgSquaredDiff = squaredDiffs.reduce((a, b) => a + b, 0) / values.length;
  const stdDev = Math.sqrt(avgSquaredDiff);
  
  return { mean, min, max, p95, stdDev };
}

export async function execute(args: string[], options: BenchmarkOptions): Promise<void> {
  const subcommand = args[0] || 'run';
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  const { backend } = options;
  if (backend !== undefined && !['ai-sdk', 'native', 'both'].includes(backend)) {
    await exitWithError(outputFormat, `Unknown backend: ${backend}. Use ai-sdk, native or both.`, {
      code: ERROR_CODES.INVALID_ARGS, exitCode: EXIT_CODES.INVALID_ARGS,
    });
  }
  if (backend !== undefined && ['import', 'memory'].includes(subcommand)) {
    console.error(`--backend has no effect on benchmark ${subcommand}, which calls no model.`);
  }

  switch (subcommand) {
    case 'run':
      await runAllBenchmarks(args.slice(1), options, outputFormat);
      break;
    case 'import':
      await importBenchmark(args.slice(1), options, outputFormat);
      break;
    case 'memory':
      await memoryBenchmark(args.slice(1), options, outputFormat);
      break;
    case 'latency':
      await latencyBenchmark(args.slice(1), options, outputFormat);
      break;
    case 'streaming':
      await streamingBenchmark(args.slice(1), options, outputFormat);
      break;
    case 'embedding':
      await embeddingBenchmark(args.slice(1), options, outputFormat);
      break;
    default:
      if (outputFormat === 'json') {
        outputJson(formatError(ERROR_CODES.INVALID_ARGS, `Unknown subcommand: ${subcommand}`));
      } else {
        await pretty.error(`Unknown subcommand: ${subcommand}`);
        await pretty.info('Available subcommands: run, import, memory, latency, streaming, embedding');
      }
      process.exit(EXIT_CODES.INVALID_ARGS);
  }
}

/**
 * Run all benchmarks
 */
async function runAllBenchmarks(args: string[], options: BenchmarkOptions, outputFormat: string): Promise<void> {
  const iterations = options.iterations || 5;
  const results: BenchmarkResult[] = [];
  
  if (outputFormat !== 'json') {
    await pretty.success('Running All Benchmarks');
    console.log(`Iterations: ${iterations}`);
    console.log('');
  }
  
  // Import benchmark
  const importResult = await measureImportTime(iterations);
  results.push(importResult);
  
  // Memory benchmark
  const memoryResult = await measureMemory(iterations);
  results.push(memoryResult);
  
  // Latency benchmark (mock mode unless --real)
  if (options.real) {
    results.push(...await measureEach(options, (backend) => measureLatency(iterations, true, backend)));
  } else {
    results.push(...await measureEach(options, (backend) => measureLatency(iterations, false, backend)));
  }
  
  const report: BenchmarkReport = {
    timestamp: new Date().toISOString(),
    results,
  };
  
  if (outputFormat === 'json') {
    outputJson(formatBenchmarkSuccess(report));
  } else {
    printBenchmarkTable(results);
    if (!options.real) {
      console.log('');
      await pretty.info('Use --real flag to run benchmarks with real API calls');
    }
  }
}

/**
 * Benchmark import time
 */
async function importBenchmark(args: string[], options: BenchmarkOptions, outputFormat: string): Promise<void> {
  const iterations = options.iterations || 10;
  
  if (outputFormat !== 'json') {
    await pretty.success('Import Time Benchmark');
    console.log(`Iterations: ${iterations}`);
    console.log('');
  }
  
  const results: BenchmarkResult[] = [];
  
  // Measure core import (without AI SDK)
  const coreResult = await measureCoreImportTime(iterations);
  results.push(coreResult);
  
  // Measure AI SDK import
  const aiSdkResult = await measureAISDKImportTime(iterations);
  results.push(aiSdkResult);
  
  // Measure full import (with AI SDK loaded)
  const fullResult = await measureImportTime(iterations);
  results.push(fullResult);
  
  if (outputFormat === 'json') {
    outputJson(formatBenchmarkSuccess({ results }));
  } else {
    printBenchmarkTable(results);
    console.log('');
    
    // Show comparison
    const overhead = aiSdkResult.mean;
    console.log(`AI SDK import overhead: ${overhead.toFixed(2)}ms`);
    console.log(`Core import (no AI SDK): ${coreResult.mean.toFixed(2)}ms`);
  }
}

/**
 * Benchmark memory usage
 */
async function memoryBenchmark(args: string[], options: BenchmarkOptions, outputFormat: string): Promise<void> {
  const iterations = options.iterations || 5;
  
  if (outputFormat !== 'json') {
    await pretty.success('Memory Usage Benchmark');
    console.log(`Iterations: ${iterations}`);
    console.log('');
  }
  
  const result = await measureMemory(iterations);
  
  if (outputFormat === 'json') {
    outputJson(formatBenchmarkSuccess({ result }));
  } else {
    printBenchmarkTable([result]);
  }
}

/**
 * Benchmark first-call latency
 */
async function latencyBenchmark(args: string[], options: BenchmarkOptions, outputFormat: string): Promise<void> {
  const iterations = options.iterations || 3;
  const useReal = options.real || false;
  
  if (outputFormat !== 'json') {
    await pretty.success('First-Call Latency Benchmark');
    console.log(`Iterations: ${iterations}`);
    console.log(`Mode: ${useReal ? 'Real API' : 'Mock'}`);
    console.log('');
  }
  
  const results = await measureEach(options, (backend) => measureLatency(iterations, useReal, backend));
  
  if (outputFormat === 'json') {
    outputJson(formatBenchmarkSuccess(results.length === 1 ? { result: results[0] } : { results }));
  } else {
    printBenchmarkTable(results);
    if (!useReal) {
      console.log('');
      await pretty.info('Use --real flag to measure with real API calls');
    }
  }
}

/**
 * Benchmark streaming throughput
 */
async function streamingBenchmark(args: string[], options: BenchmarkOptions, outputFormat: string): Promise<void> {
  const iterations = options.iterations || 3;
  const useReal = options.real || false;
  
  if (outputFormat !== 'json') {
    await pretty.success('Streaming Throughput Benchmark');
    console.log(`Iterations: ${iterations}`);
    console.log(`Mode: ${useReal ? 'Real API' : 'Mock'}`);
    console.log('');
  }
  
  if (!useReal) {
    if (outputFormat === 'json') {
      outputJson(formatBenchmarkSuccess({ 
        message: 'Streaming benchmark requires --real flag',
        result: null 
      }));
    } else {
      await pretty.info('Streaming benchmark requires --real flag for meaningful results');
    }
    return;
  }
  
  const results = await measureEach(options, (backend) => measureStreaming(iterations, backend));
  
  if (outputFormat === 'json') {
    outputJson(formatBenchmarkSuccess(results.length === 1 ? { result: results[0] } : { results }));
  } else {
    printBenchmarkTable(results);
  }
}

/**
 * Benchmark embedding throughput
 */
async function embeddingBenchmark(args: string[], options: BenchmarkOptions, outputFormat: string): Promise<void> {
  const iterations = options.iterations || 3;
  const useReal = options.real || false;
  
  if (outputFormat !== 'json') {
    await pretty.success('Embedding Throughput Benchmark');
    console.log(`Iterations: ${iterations}`);
    console.log(`Mode: ${useReal ? 'Real API' : 'Mock'}`);
    console.log('');
  }
  
  if (!useReal) {
    if (outputFormat === 'json') {
      outputJson(formatBenchmarkSuccess({ 
        message: 'Embedding benchmark requires --real flag',
        result: null 
      }));
    } else {
      await pretty.info('Embedding benchmark requires --real flag for meaningful results');
    }
    return;
  }
  
  const results = await measureEach(options, (backend) => measureEmbedding(iterations, backend));
  
  if (outputFormat === 'json') {
    outputJson(formatBenchmarkSuccess(results.length === 1 ? { result: results[0] } : { results }));
  } else {
    printBenchmarkTable(results);
  }
}

// Measurement functions

type Backend = 'ai-sdk' | 'native';

/** One result, or with `--backend` one for each client named there. */
async function measureEach(
  { backend }: BenchmarkOptions, measure: (backend?: Backend) => Promise<BenchmarkResult>
): Promise<BenchmarkResult[]> {
  if (backend === undefined) return [await measure()];
  const results: BenchmarkResult[] = [];
  for (const one of backend === 'both' ? ['native', 'ai-sdk'] as const : [backend]) {
    const result = await measure(one);
    results.push({ ...result, name: `${result.name} ${one}` });
  }
  return results;
}

/** The model for an Agent that must use `backend`; without one the Agent chooses. */
async function modelOn(backend?: Backend): Promise<{ llm?: LLMProvider }> {
  if (!backend) return {};
  const { getDefaultModel, resolveBackend } = await import('../../llm/backend-resolver');
  return { llm: (await resolveBackend(getDefaultModel(), { backend })).provider };
}

/** Time to import `entry` in a new process: in this one most of it is loaded already. */
async function measureImport(name: string, entry: string | undefined, iterations: number): Promise<BenchmarkResult> {
  const { execFileSync } = await import('child_process');
  const script = 'const t = performance.now(); require(process.argv[1]); console.log(performance.now() - t)';
  const times: number[] = [];
  for (let i = 0; entry && i < iterations; i++) {
    times.push(Number(execFileSync(process.execPath, ['-e', script, entry], { encoding: 'utf8' })));
  }
  return { name, iterations: times.length, ...calculateStats(times), unit: 'ms' };
}

const measureImportTime = (iterations: number) =>
  measureImport('Full Import', nodeRequire().resolve('praisonai'), iterations);
const measureCoreImportTime = (iterations: number) =>
  measureImport('Core Import (Agent)', nodeRequire().resolve('praisonai/core'), iterations);

/** Zero runs when `ai` is not installed. */
async function measureAISDKImportTime(iterations: number): Promise<BenchmarkResult> {
  let entry: string | undefined;
  try {
    entry = nodeRequire().resolve('ai');
  } catch {
    // AI SDK not installed
  }
  return measureImport(entry ? 'AI SDK Import' : 'AI SDK Import (not installed)', entry, iterations);
}

async function measureMemory(iterations: number): Promise<BenchmarkResult> {
  const measurements: number[] = [];
  
  for (let i = 0; i < iterations; i++) {
    // Force GC if available
    if (global.gc) global.gc();
    
    const before = process.memoryUsage().heapUsed;
    
    // Import and create an agent
    const { Agent } = await import('../../agent/simple');
    const agent = new Agent({ instructions: 'Test agent' });
    
    const after = process.memoryUsage().heapUsed;
    measurements.push((after - before) / 1024 / 1024); // Convert to MB
    
    // Keep reference to prevent GC
    void agent;
  }
  
  const stats = calculateStats(measurements);
  return {
    name: 'Memory (Agent creation)',
    iterations,
    ...stats,
    unit: 'MB',
  };
}

async function measureLatency(iterations: number, useReal: boolean, backend?: Backend): Promise<BenchmarkResult> {
  const times: number[] = [];
  
  if (useReal) {
    const { Agent } = await import('../../agent/simple');
    
    for (let i = 0; i < iterations; i++) {
      const agent = new Agent({ 
        instructions: 'Say "OK" and nothing else.',
        stream: false,
        ...await modelOn(backend),
      });
      
      const start = performance.now();
      await agent.chat('Hi');
      const end = performance.now();
      times.push(end - start);
    }
  } else {
    // Mock latency measurement
    for (let i = 0; i < iterations; i++) {
      const start = performance.now();
      // Simulate backend resolution
      const { resolveBackend } = await import('../../llm/backend-resolver');
      await resolveBackend(`openai/${FALLBACK_DEFAULT_MODEL}`, { backend });
      const end = performance.now();
      times.push(end - start);
    }
  }
  
  const stats = calculateStats(times);
  return {
    name: useReal ? 'First-Call Latency (Real)' : 'Backend Resolution',
    iterations,
    ...stats,
    unit: 'ms',
  };
}

async function measureStreaming(iterations: number, backend?: Backend): Promise<BenchmarkResult> {
  const throughputs: number[] = [];
  
  const { Agent } = await import('../../agent/simple');
  
  for (let i = 0; i < iterations; i++) {
    const agent = new Agent({ 
      instructions: 'Count from 1 to 20.',
      stream: true,
      ...await modelOn(backend),
    });
    
    const start = performance.now();
    // Note: This is a simplified measurement
    const response = await agent.chat('Count');
    const tokenCount = response.split(/\s+/).length;
    const end = performance.now();
    const duration = (end - start) / 1000; // seconds
    throughputs.push(tokenCount / duration);
  }
  
  const stats = calculateStats(throughputs);
  return {
    name: 'Streaming Throughput',
    iterations,
    ...stats,
    unit: 'tokens/sec',
  };
}

async function measureEmbedding(iterations: number, backend?: Backend): Promise<BenchmarkResult> {
  const throughputs: number[] = [];
  
  const { embedMany } = await import('../../llm/embeddings');
  
  // Test texts
  const texts = Array(10).fill(0).map((_, i) => `This is test text number ${i + 1} for embedding benchmark.`);
  
  for (let i = 0; i < iterations; i++) {
    const start = performance.now();
    await embedMany(texts, { backend });
    const end = performance.now();
    const duration = (end - start) / 1000; // seconds
    throughputs.push(texts.length / duration);
  }
  
  const stats = calculateStats(throughputs);
  return {
    name: 'Embedding Throughput',
    iterations,
    ...stats,
    unit: 'vectors/sec',
  };
}

function printBenchmarkTable(results: BenchmarkResult[]): void {
  const nameWidth = Math.max(30, ...results.map((r) => r.name.length + 1));
  const line = '─'.repeat(nameWidth + 53);
  console.log('Benchmark Results');
  console.log(line);
  console.log(
    'Name'.padEnd(nameWidth) +
    'Mean'.padStart(10) +
    'Min'.padStart(10) +
    'Max'.padStart(10) +
    'P95'.padStart(10) +
    'Unit'.padStart(13)
  );
  console.log(line);
  
  for (const r of results) {
    console.log(
      r.name.padEnd(nameWidth) +
      r.mean.toFixed(2).padStart(10) +
      r.min.toFixed(2).padStart(10) +
      r.max.toFixed(2).padStart(10) +
      r.p95.toFixed(2).padStart(10) +
      r.unit.padStart(13)
    );
  }
  
  console.log(line);
}

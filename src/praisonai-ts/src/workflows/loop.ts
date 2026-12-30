/**
 * Loop Pattern - Iterate over items executing a step for each
 * 
 * Supports iteration over:
 * - Arrays (from variables)
 * - CSV files
 * - Text files (one item per line)
 * 
 * @example Array iteration
 * ```typescript
 * const workflow = new Workflow('process-items');
 * workflow.addStep({
 *   name: 'processor',
 *   execute: async (input, ctx) => ctx.get('currentItem')
 * });
 * 
 * const result = await loop(agent, { over: 'items' })
 *   .run({ items: ['a', 'b', 'c'] }, context);
 * ```
 * 
 * @example CSV iteration
 * ```typescript
 * const result = await loop(agent, { fromCsv: './data.csv' })
 *   .run({}, context);
 * ```
 */

import { ignoreResult } from '../utils/callback';
import { Logger } from '../utils/logger';
import { randomUUID } from '../utils/uuid';
import { chatInScope, effectiveWorkers, forkContext, isTeamTask, mergeForks, runPool, valueOf } from './loop-scope';
import type { WorkflowContext } from './index';

/**
 * Configuration for Loop pattern
 */
export interface LoopConfig<T = any> {
    /** Variable name containing array to iterate over */
    over?: string;
    /** Path to CSV file to iterate over */
    fromCsv?: string;
    /** Path to text file (one item per line) */
    fromFile?: string;
    /** Variable name for current item (default: 'item') */
    varName?: string;
    /** Maximum iterations (safety limit, default: 1000) */
    maxIterations?: number;
    /** Continue on error (default: false) */
    continueOnError?: boolean;
    /** Callback for each iteration */
    onIteration?: (item: T, index: number, total: number) => void;
    /** Callback for each item that fails */
    onError?: (error: Error, item: T) => void;
    /** Run iterations concurrently, each with its own copy of the context (default: false). Python: parallel */
    parallel?: boolean;
    /** Cap on concurrent iterations when `parallel` is set (default: DEFAULT_MAX_PARALLEL_WORKERS). Python: max_workers */
    maxWorkers?: number;
    /** Context variable that receives every iteration's output (default: 'loop_outputs'). Python: output_variable */
    outputVariable?: string;
}

/**
 * Result from Loop execution
 */
export interface LoopResult<T = any> {
    /** Results from each iteration */
    results: T[];
    /** Total iterations executed */
    iterations: number;
    /** Any errors that occurred */
    errors: Array<{ index: number; error: Error }>;
    /** Whether all iterations completed successfully */
    success: boolean;
}

/**
 * Loop class - Iterate over items executing an agent/step for each
 */
export class Loop<TStep = any, TItem = any, TOutput = string> {
    private _id?: string;
    /** Made at the first use: Cloudflare Workers have no random values while a module loads. */
    get id(): string { return (this._id ??= randomUUID()); }
    readonly step: TStep;
    readonly config: Required<Omit<LoopConfig<TItem>, 'maxWorkers'>> & { maxWorkers?: number };

    constructor(step: TStep, config: LoopConfig<TItem> = {}) {
        this.step = step;
        this.config = {
            over: config.over ?? '',
            fromCsv: config.fromCsv ?? '',
            fromFile: config.fromFile ?? '',
            varName: config.varName ?? 'item',
            maxIterations: config.maxIterations ?? 1000,
            continueOnError: config.continueOnError ?? false,
            onIteration: config.onIteration ?? (() => { }),
            onError: config.onError ?? (() => { }),
            parallel: config.parallel ?? false,
            maxWorkers: config.maxWorkers,
            outputVariable: config.outputVariable ?? '',
        };
    }

    /**
     * Get items to iterate over from context or file.
     * Public so AgentFlow can drive iterations itself (nested patterns, parallel).
     */
    async getItems(context: WorkflowContext): Promise<TItem[]> {
        // Priority: over (variable) > fromCsv > fromFile

        // 1. From variable in context
        if (this.config.over) {
            const items = context.metadata[this.config.over];
            if (Array.isArray(items)) {
                return items;
            }
            throw new Error(`Variable '${this.config.over}' is not an array or not found in context`);
        }

        // 2. From CSV file
        if (this.config.fromCsv) {
            return this.loadCsv(this.config.fromCsv);
        }

        // 3. From text file (line by line)
        if (this.config.fromFile) {
            return this.loadTextFile(this.config.fromFile);
        }

        throw new Error('Loop requires one of: over (variable name), fromCsv, or fromFile');
    }

    /**
     * Load items from CSV file
     */
    private async loadCsv(filePath: string): Promise<TItem[]> {
        // Lazy import to avoid bundling fs in browser
        const fs = await import('fs').catch(() => null);
        if (!fs) {
            throw new Error('CSV loading requires Node.js fs module');
        }

        const { parseCsv } = await import('../agent/engine/task-input-file');
        const records = parseCsv(fs.readFileSync(filePath, 'utf-8'), {
            escapeBackslash: false,
            skipWhitespaceRecords: true,
        });
        if (records.length === 0) return [];

        const headers = records[0].map(value => value.trim());
        return records.slice(1).map(values => {
            const item: Record<string, string> = {};
            headers.forEach((header, idx) => {
                item[header] = values[idx]?.trim() ?? '';
            });
            return item as TItem;
        });
    }

    /**
     * Load items from text file (one per line)
     */
    private async loadTextFile(filePath: string): Promise<TItem[]> {
        const fs = await import('fs').catch(() => null);
        if (!fs) {
            throw new Error('Text file loading requires Node.js fs module');
        }

        const content = fs.readFileSync(filePath, 'utf-8');
        return content
            .split('\n')
            .map(line => line.trim())
            .filter(line => line.length > 0) as TItem[];
    }

    /**
     * Execute an agent/step with a specific item
     */
    private async executeStep(
        item: TItem,
        index: number,
        context: WorkflowContext
    ): Promise<TOutput> {
        // Update context with current item
        context.metadata[this.config.varName] = item;
        context.metadata['loopIndex'] = index;

        // Several steps: each is given what the one before it returned.
        let value: any = item;
        for (const step of Array.isArray(this.step) ? this.step : [this.step]) {
            value = await this.executeOne(step, value, context);
        }
        return value;
    }

    private async executeOne(step: any, input: any, context: WorkflowContext): Promise<any> {
        if (typeof step === 'function') {
            return await step(input, context);
        }
        if (isTeamTask(step)) {
            return (await import('./team-task-step')).runTeamTask(step, input, context);
        }
        const text = typeof input === 'string' ? input : JSON.stringify(input);

        // If step has a chat method (Agent-like)
        if (step && typeof step.chat === 'function') {
            return await chatInScope(step, text, context);
        }

        // If step has an execute method (Task-like)
        if (step && typeof step.execute === 'function') {
            return await step.execute(text, context);
        }

        throw new Error('Step must be a function, Agent (with chat method), or have execute method');
    }

    /**
     * Run the loop over all items
     */
    async run(
        input: Record<string, any> | TItem[],
        context?: WorkflowContext
    ): Promise<LoopResult<TOutput>> {
        // Create context if not provided
        const ctx = context ?? createLoopContext();

        // Merge input into context metadata
        if (!Array.isArray(input)) {
            Object.assign(ctx.metadata, input);
        }

        const items = Array.isArray(input) && !this.config.over
            ? input
            : await this.getItems(ctx);
        const total = Math.min(items.length, this.config.maxIterations);

        const outputs = new Map<number, TOutput>();
        const errors: Array<{ index: number; error: Error }> = [];
        const stopped = (): boolean => errors.length > 0 && !this.config.continueOnError;

        const runItem = async (i: number, scope: WorkflowContext): Promise<void> => {
            notAwaited('onIteration', this.config.onIteration(items[i], i, total));
            try {
                outputs.set(i, await this.executeStep(items[i], i, scope));
            } catch (error) {
                const err = error instanceof Error ? error : new Error(String(error));
                errors.push({ index: i, error: err });
                notAwaited('onError', this.config.onError(err, items[i]));
            }
        };

        if (this.config.parallel && total > 1) {
            const scopes: WorkflowContext[] = [];
            const workers = effectiveWorkers(this.config.maxWorkers, total);
            await runPool(total, workers, (i) => runItem(i, (scopes[i] = forkContext(ctx))), stopped);
            mergeForks(ctx, scopes, [this.config.varName, 'loopIndex']);
            errors.sort((a, b) => a.index - b.index);
        } else {
            await runPool(total, 1, (i) => runItem(i, ctx), stopped);
        }
        // In item order, whatever finished first.
        const results = [...outputs.keys()].sort((a, b) => a - b).map((i) => outputs.get(i) as TOutput);

        return {
            results,
            iterations: results.length + errors.length,
            errors,
            success: errors.length === 0,
        };
    }
}

/** What a callback of a loop or repeat returned. Nobody waits for it, so an async one that fails is told to the user here. */
export function notAwaited(name: string, result: unknown): void {
    ignoreResult(result, (error) => void Logger.warnAlways(`${name} of a loop or repeat failed:`, error));
}

/** The context of a `loop()` or `repeat()` that runs outside a flow. */
export function createLoopContext(): WorkflowContext {
    return {
        workflowId: randomUUID(),
        stepResults: new Map(),
        metadata: {},
        get<T>(name: string): T | undefined {
            return valueOf<T>(this, name);
        },
        set(key: string, value: any): void {
            this.metadata[key] = value;
        },
    };
}

/**
 * Convenience function to create a Loop
 * 
 * @example
 * ```typescript
 * import { loop, Agent } from 'praisonai';
 * 
 * const processor = new Agent({ instructions: "Process {{item}}" });
 * const loopPattern = loop(processor, { over: 'items' });
 * 
 * const result = await loopPattern.run({ items: ['a', 'b', 'c'] });
 * console.log(result.results); // ['processed a', 'processed b', 'processed c']
 * ```
 */
export function loop<TStep = any, TItem = any>(
    step: TStep,
    config?: LoopConfig<TItem>
): Loop<TStep, TItem> {
    return new Loop(step, config);
}

// Default export
export default Loop;

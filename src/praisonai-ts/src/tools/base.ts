/**
 * BaseTool - Abstract base class for creating custom tools (plugins)
 * 
 * This provides the same extensibility pattern as Python's BaseTool.
 * External developers can create plugins by extending BaseTool.
 * 
 * Usage:
 *   import { BaseTool } from 'praisonai';
 * 
 *   class MyTool extends BaseTool {
 *     name = 'my_tool';
 *     description = 'Does something useful';
 *     
 *     async run(params: { query: string }): Promise<string> {
 *       return `Result for ${params.query}`;
 *     }
 *   }
 */

import { isSchemaObject, toToolParameters } from '../schema/to-json-schema';
import { checkArguments, ToolValidationError } from '../schema/check-arguments';
import type { ToolContext } from './decorator';
import type { ArgsOf, InputOf, NotASchema, SchemaLike, Written } from './infer';

export { ToolValidationError };

export interface ToolResult<T = any> {
  output: T;
  success: boolean;
  error?: string;
  metadata?: Record<string, any>;
}

export interface ToolParameters {
  type: 'object';
  properties: Record<string, {
    type: string;
    description?: string;
    enum?: string[];
    default?: any;
  }>;
  required?: string[];
}

/** Converted schemas of class-based tools, so each is converted once and not on every read. */
const converted = new WeakMap<object, ToolParameters>();

function parametersOf(tool: { name: string; parameters?: any }): ToolParameters {
  const source = tool.parameters;
  if (!isSchemaObject(source)) return toToolParameters(source, `Tool '${tool.name}'`);
  let parameters = converted.get(source);
  if (!parameters) {
    parameters = toToolParameters(source, `Tool '${tool.name}'`) as ToolParameters;
    converted.set(source, parameters);
  }
  return parameters;
}

/**
 * Abstract base class for all PraisonAI tools.
 * 
 * Subclass this to create custom tools that can be:
 * - Used directly by agents
 * - Distributed as npm packages (plugins)
 * - Auto-discovered via package.json
 */
export abstract class BaseTool<TParams = any, TResult = any> {
  /** Unique identifier for the tool */
  abstract name: string;
  
  /** Human-readable description (used by LLM) */
  abstract description: string;
  
  /** Tool version string */
  version: string = '1.0.0';
  
  /** Parameters: JSON Schema, or a zod schema (zod 3 or 4) */
  parameters?: ToolParameters | any;

  /**
   * Execute the tool with given arguments.
   * This method must be implemented by subclasses. An Agent also gives the
   * context: `signal` tells a tool that its run was cancelled.
   */
  abstract run(params: TParams, context?: ToolContext): Promise<TResult> | TResult;

  /**
   * Check the arguments against {@link parameters}, then run the tool. This is
   * what an Agent calls; arguments that do not fit throw a ToolValidationError.
   */
  async execute(params: TParams, context?: ToolContext): Promise<TResult> {
    return this.run(await checkArguments(this.parameters, params, this.name), context);
  }

  /**
   * Execute tool with error handling, returning ToolResult.
   */
  async safeRun(params: TParams): Promise<ToolResult<TResult>> {
    try {
      const output = await this.run(await checkArguments(this.parameters, params, this.name));
      return { output, success: true };
    } catch (error: any) {
      return {
        output: null as any,
        success: false,
        error: error.message
      };
    }
  }

  /**
   * Get OpenAI-compatible function schema for this tool.
   */
  getSchema(): { type: 'function'; function: { name: string; description: string; parameters: any } } {
    return {
      type: 'function',
      function: {
        name: this.name,
        description: this.description,
        parameters: parametersOf(this)
      }
    };
  }

  /** The schema an Agent sends to the model: {@link getSchema}, unless an override gives another format or name. */
  toOpenAITool(): { type: string; function: any } {
    const own = this.getSchema();
    return own?.type === 'function' && own.function?.name === this.name ? own : BaseTool.prototype.getSchema.call(this);
  }

  /**
   * Validate the tool configuration.
   */
  validate(): boolean {
    const errors: string[] = [];

    if (!this.name || typeof this.name !== 'string') {
      errors.push("Tool must have a non-empty string 'name'");
    }

    if (!this.description || typeof this.description !== 'string') {
      errors.push("Tool must have a non-empty string 'description'");
    }

    if (errors.length > 0) {
      throw new ToolValidationError(`Tool '${this.name}' validation failed: ${errors.join('; ')}`);
    }

    return true;
  }

  toString(): string {
    return `${this.constructor.name}(name='${this.name}')`;
  }
}

/**
 * Validate any tool-like object (Python `tools.base.validate_tool`).
 *
 * Raises {@link ToolValidationError} on an invalid tool; returns `true`
 * otherwise. This — not the factory registry's install/env report — is the
 * function the Python-named `validate_tool` export resolves to.
 */
export function validateTool(tool: any): boolean {
  if (tool instanceof BaseTool) {
    return tool.validate();
  }

  // Anything carrying its own validate() (a FunctionTool, a duck-typed
  // BaseTool) validates itself, so a malformed tool reports WHAT is wrong
  // instead of passing on the mere presence of a name.
  if (tool && typeof tool.validate === 'function') {
    return tool.validate();
  }

  if (typeof tool === 'function' || (tool && typeof tool.run === 'function') ||
      (tool && typeof tool.execute === 'function')) {
    const name = tool.name || tool.__name__;
    if (!name) {
      throw new ToolValidationError('Tool must have a name');
    }
    return true;
  }

  throw new ToolValidationError(`Invalid tool type: ${typeof tool}`);
}

/** Python `validate_tool(tool)`. */
export const validate_tool = validateTool;

interface CreateToolConfig<TParams, TResult> {
  name: string;
  description: string;
  /** JSON Schema, or a zod schema (zod 3 or 4) */
  parameters?: ToolParameters | any;
  /** What the tool does. */
  run?: (params: TParams, context?: ToolContext) => Promise<TResult> | TResult;
  /** Another name for `run`. */
  execute?: (params: TParams, context?: ToolContext) => Promise<TResult> | TResult;
}

/**
 * Create a simple tool from a function (alternative to class-based approach)
 *
 * With a schema object (zod, Valibot, ...) as `parameters`, the type of the
 * arguments follows from it.
 */
export function createTool<TSchema extends SchemaLike, TResult = any>(
  config: CreateToolConfig<ArgsOf<TSchema>, TResult> & { parameters: TSchema }
): BaseTool<InputOf<TSchema>, TResult>;
export function createTool<TParams = any, TResult = any>(
  config: CreateToolConfig<TParams, TResult> & NotASchema
): BaseTool<TParams, TResult>;
/** With the types written out: `createTool<Args, Result>({ ... })`. */
export function createTool<TParams = never, TResult = any>(
  config: [TParams] extends [never] ? never : CreateToolConfig<Written<TParams>, TResult>
): BaseTool<TParams, TResult>;
export function createTool(config: CreateToolConfig<any, any>): BaseTool {
  const { name, description } = config;
  const run = config.run ?? config.execute;
  if (typeof run !== 'function') {
    throw new TypeError(`Tool '${name}': createTool() needs a \`run\` (or \`execute\`) function`);
  }
  const parameters: ToolParameters | undefined =
    config.parameters && toToolParameters(config.parameters, `Tool '${name}'`);
  const getSchema = () => ({
    type: 'function' as const,
    function: { name, description, parameters: parameters || { type: 'object', properties: {}, required: [] } }
  });
  // Called on `config`, as before, for functions that use `this`.
  const execute = async (params: any, context?: ToolContext) =>
    run.call(config, await checkArguments(config.parameters, params, name), context);
  return {
    name,
    description,
    version: '1.0.0',
    parameters,
    run,
    execute,
    safeRun: async (params: any) => {
      try {
        return { output: await execute(params), success: true };
      } catch (error: any) {
        return { output: null as any, success: false, error: error.message };
      }
    },
    getSchema,
    toOpenAITool: getSchema,
    validate: () => true,
    toString: () => `Tool(name='${name}')`
  } as unknown as BaseTool;
}

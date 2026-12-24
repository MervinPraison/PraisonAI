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

export interface ToolResult<T = any> {
  output: T;
  success: boolean;
  error?: string;
  metadata?: Record<string, any>;
}

export class ToolValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ToolValidationError';
  }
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
   * This method must be implemented by subclasses.
   */
  abstract run(params: TParams): Promise<TResult> | TResult;

  /**
   * Allow tool to be called directly like a function.
   */
  async execute(params: TParams): Promise<TResult> {
    return this.run(params);
  }

  /**
   * Execute tool with error handling, returning ToolResult.
   */
  async safeRun(params: TParams): Promise<ToolResult<TResult>> {
    try {
      const output = await this.run(params);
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

/**
 * Create a simple tool from a function (alternative to class-based approach)
 */
export function createTool<TParams = any, TResult = any>(config: {
  name: string;
  description: string;
  /** JSON Schema, or a zod schema (zod 3 or 4) */
  parameters?: ToolParameters | any;
  run: (params: TParams) => Promise<TResult> | TResult;
}): BaseTool<TParams, TResult> {
  const parameters: ToolParameters | undefined =
    config.parameters && toToolParameters(config.parameters, `Tool '${config.name}'`);
  const getSchema = () => ({
    type: 'function' as const,
    function: {
      name: config.name,
      description: config.description,
      parameters: parameters || { type: 'object', properties: {}, required: [] }
    }
  });
  return {
    name: config.name,
    description: config.description,
    version: '1.0.0',
    parameters,
    run: config.run,
    execute: async (params: TParams) => config.run(params),
    safeRun: async (params: TParams) => {
      try {
        const output = await config.run(params);
        return { output, success: true };
      } catch (error: any) {
        return { output: null as any, success: false, error: error.message };
      }
    },
    getSchema,
    toOpenAITool: getSchema,
    validate: () => true,
    toString: () => `Tool(name='${config.name}')`
  } as BaseTool<TParams, TResult>;
}

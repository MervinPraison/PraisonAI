/**
 * Custom Tool Registration API
 * 
 * Clean API to register custom tools (local + npm) with minimal friction.
 */

import type { ToolMetadata, PraisonTool, ToolExecutionContext, ToolParameterSchema } from '../registry/types';
import { getToolsRegistry } from '../registry/registry';
import { toToolParameters } from '../../schema/to-json-schema';
import { importable, nodeRequire } from '../../utils/node-require';
import { functionTool } from '../agent-tools';

export interface CustomToolConfig<TInput = unknown, TOutput = unknown> {
  /** Unique tool identifier */
  id: string;
  /** Display name */
  name: string;
  /** Tool description (used by LLM) */
  description: string;
  /** Parameter schema: JSON Schema, or a zod schema (zod 3 or 4) */
  parameters?: ToolParameterSchema | any;
  /** Execute function */
  execute: (input: TInput, context?: ToolExecutionContext) => Promise<TOutput> | TOutput;
  /** Tags for categorization */
  tags?: string[];
  /** Documentation slug */
  docsSlug?: string;
}

function parametersOf(config: { name: string; parameters?: any }): ToolParameterSchema {
  if (!config.parameters) return { type: 'object', properties: {} };
  return toToolParameters(config.parameters, `Tool '${config.name}'`);
}

/**
 * Register a custom tool with the global registry
 */
export function registerCustomTool<TInput = unknown, TOutput = unknown>(
  config: CustomToolConfig<TInput, TOutput>
): PraisonTool<TInput, TOutput> {
  const metadata: ToolMetadata = {
    id: config.id,
    displayName: config.name,
    description: config.description,
    tags: config.tags || ['custom'],
    requiredEnv: [],
    optionalEnv: [],
    install: {
      npm: '# Custom tool - no installation required',
      pnpm: '# Custom tool - no installation required',
      yarn: '# Custom tool - no installation required',
      bun: '# Custom tool - no installation required',
    },
    docsSlug: config.docsSlug || `tools/custom/${config.id}`,
    capabilities: {},
    packageName: 'custom',
  };

  const tool: PraisonTool<TInput, TOutput> = {
    name: config.name,
    description: config.description,
    parameters: parametersOf(config),
    execute: async (input: TInput, context?: ToolExecutionContext): Promise<TOutput> => {
      return config.execute(input, context);
    },
  };

  // Register with the global registry
  const registry = getToolsRegistry();
  registry.register(metadata, () => tool as PraisonTool<unknown, unknown>);

  return tool;
}

/**
 * Create a custom tool without registering it
 */
export function createCustomTool<TInput = unknown, TOutput = unknown>(
  config: CustomToolConfig<TInput, TOutput>
): PraisonTool<TInput, TOutput> {
  return {
    name: config.name,
    description: config.description,
    parameters: parametersOf(config),
    execute: async (input: TInput, context?: ToolExecutionContext): Promise<TOutput> => {
      return config.execute(input, context);
    },
  };
}

/**
 * Register a tool from an npm package
 */
export async function registerNpmTool(
  packageName: string,
  toolName?: string
): Promise<PraisonTool<unknown, unknown>> {
  try {
    const pkg = await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ packageName);
    
    // Try to find the tool export
    const toolExport = toolName 
      ? pkg[toolName] 
      : pkg.default || pkg.tool || pkg[Object.keys(pkg)[0]];

    if (!toolExport) {
      throw new Error(`Could not find tool export in package "${packageName}"`);
    }

    // If it's a function, call it to get the tool
    const tool = typeof toolExport === 'function' ? toolExport() : toolExport;

    // Validate it has the required properties
    if (!tool.name || !tool.execute) {
      throw new Error(`Invalid tool structure in package "${packageName}"`);
    }

    // Register with the registry
    const metadata: ToolMetadata = {
      id: `npm:${packageName}${toolName ? `:${toolName}` : ''}`,
      displayName: tool.name,
      description: tool.description || `Tool from ${packageName}`,
      tags: ['npm', 'external'],
      requiredEnv: [],
      optionalEnv: [],
      install: {
        npm: `npm install ${packageName}`,
        pnpm: `pnpm add ${packageName}`,
        yarn: `yarn add ${packageName}`,
        bun: `bun add ${packageName}`,
      },
      docsSlug: `tools/npm/${packageName.replace(/[@/]/g, '-')}`,
      capabilities: {},
      packageName,
    };

    const registry = getToolsRegistry();
    registry.register(metadata, () => tool);

    return tool;
  } catch (error) {
    throw new Error(
      `Failed to register tool from "${packageName}": ${error instanceof Error ? error.message : String(error)}`
    );
  }
}

const isTool = (value: any): value is PraisonTool<unknown, unknown> => Boolean(value?.name && typeof value.execute === 'function');

/** Texts, which are emptied, and comments: words in them say nothing about the code. */
const NOT_CODE = /(["'`])(?:\\[^]|(?!\1)[^\\])*\1|\/\*[^]*?\*\/|\/\/.*/g;
/** An object with `execute` in it: `execute: ...`, `async execute() {}` or `{ name, execute }`. */
const HAS_EXECUTE = /[{,]\s*(?:async\s+)?execute\s*(?:[:(,]|\}(?!\s*=))/;
/** Nothing but `() => weather`, `() => new Weather()` or `() => weatherTool(settings)`. */
const GIVES_A_TOOL = /^(?:function\b[^(]*)?\([^)]*\)\s*(?:=>\s*)?(?:\{\s*return\s+)?(?:new\s+[\w$.]+\s*(?:\([^()]*\))?|[\w$.]*tool\w*\)?\s*\([^;]*\)|[\w$]+)\s*;?\s*\}?$/i;
/** A tool named as one, inside a longer function: `createWeatherTool`, or `new WeatherTool()`. */
const NAMES_A_TOOL = /(?:\bnew\s+|\b(?:create|make|build))[\w$.]*[tT]ool\b/;

/** Whether `value` makes a tool. Any other function is the tool itself, and must not run before a model asks for it. */
function makesATool(value: Function): boolean {
  const code = String(value).replace(NOT_CODE, (_, quote?: string) => (quote ? quote + quote : ''));
  return code.startsWith('class') || HAS_EXECUTE.test(code) || (
    value.length === 0 && (GIVES_A_TOOL.test(code.trim()) || NAMES_A_TOOL.test(`${value.name} ${code}`)));
}

/** The tool that a file exports: a tool, a function that makes one, or a plain function. */
function exportedTool(exported: Record<string, any>, filePath: string, toolName?: string): PraisonTool<unknown, unknown> {
  // `exports.weather = ...` of a CommonJS file arrives inside `default`, and so does `exports.default`.
  const { default: main } = exported;
  const all = main && typeof main === 'object' && !isTool(main) ? { ...main, ...exported, default: main.default } : exported;
  const key = toolName ?? ['default', 'tool', ...Object.keys(all)].find((name) => all[name] && name !== '__esModule');
  const value = key === undefined ? undefined : all[key];
  if (!value) throw new Error(`Could not find tool export in file "${filePath}"`);
  if (typeof value !== 'function') {
    if (!isTool(value)) throw new Error(`Invalid tool structure in file "${filePath}": export a function, or an object with name and execute`);
    return value;
  }
  const made = makesATool(value) ? value() : undefined;
  if (isTool(made)) return made;
  // A function without a name of its own goes by its export, or by its file.
  const own = [value.name, key].find((name) => name && !['default', 'tool'].includes(name));
  const name = own ?? filePath.replace(/^.*[\\/]|\.\w+$/g, '').replace(/\W/g, '_');
  const { definition, run } = functionTool(name, value);
  return {
    ...definition.function,
    execute: async (input: unknown) => {
      const result = await run!(input);
      if (isTool(result)) throw new Error(`"${name}" in ${filePath} returns a tool, not a result. Export the tool itself.`);
      return result;
    },
  };
}

/**
 * Register a tool from a local file path. The file exports a tool, or a plain function.
 */
export async function registerLocalTool(
  filePath: string,
  toolName?: string
): Promise<PraisonTool<unknown, unknown>> {
  try {
    // Resolve the path
    const resolvedPath = nodeRequire().resolve(filePath, { paths: [process.cwd()] });
    const tool = exportedTool(await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ /* @vite-ignore */ importable(resolvedPath)), filePath, toolName);

    const metadata: ToolMetadata = {
      id: `local:${filePath}${toolName ? `:${toolName}` : ''}`,
      displayName: tool.name,
      description: tool.description || `Tool from ${filePath}`,
      tags: ['local', 'custom'],
      requiredEnv: [],
      optionalEnv: [],
      install: {
        npm: '# Local tool - no installation required',
        pnpm: '# Local tool - no installation required',
        yarn: '# Local tool - no installation required',
        bun: '# Local tool - no installation required',
      },
      docsSlug: `tools/local`,
      capabilities: {},
      packageName: 'local',
    };

    const registry = getToolsRegistry();
    registry.register(metadata, () => tool);

    return tool;
  } catch (error) {
    throw new Error(
      `Failed to register tool from "${filePath}": ${error instanceof Error ? error.message : String(error)}`
    );
  }
}

/**
 * Decorator for creating tools from class methods
 */
export function Tool(config: Omit<CustomToolConfig, 'execute'>) {
  return function (
    target: unknown,
    propertyKey: string,
    descriptor: PropertyDescriptor
  ) {
    const originalMethod = descriptor.value;
    
    // Create and register the tool
    registerCustomTool({
      ...config,
      execute: originalMethod,
    });

    return descriptor;
  };
}

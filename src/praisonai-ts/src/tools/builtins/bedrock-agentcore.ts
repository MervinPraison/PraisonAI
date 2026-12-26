/**
 * Amazon Bedrock AgentCore Tools
 * 
 * Code Interpreter and Browser automation powered by AWS.
 * Package: bedrock-agentcore
 */

import type { ToolMetadata, PraisonTool, ToolExecutionContext } from '../registry/types';
import { MissingDependencyError } from '../registry/types';
import { isMissingPackage, MissingPackageError, optionalImport } from '../../utils/optional-import';

export const BEDROCK_AGENTCORE_METADATA: ToolMetadata = {
  id: 'bedrock-agentcore',
  displayName: 'Amazon Bedrock AgentCore',
  description: 'Code interpreter and browser automation powered by AWS Bedrock AgentCore',
  tags: ['sandbox', 'code', 'browser', 'aws'],
  requiredEnv: [], // Uses AWS credentials from environment/config
  optionalEnv: ['AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_REGION'],
  install: {
    npm: 'npm install bedrock-agentcore',
    pnpm: 'pnpm add bedrock-agentcore',
    yarn: 'yarn add bedrock-agentcore',
    bun: 'bun add bedrock-agentcore',
  },
  docsSlug: 'tools/bedrock-agentcore',
  capabilities: {
    sandbox: true,
    code: true,
    browser: true,
  },
  packageName: 'bedrock-agentcore',
};

// Code Interpreter types
export interface CodeInterpreterConfig {
  /** Default: python */
  language?: 'python' | 'javascript' | 'typescript';
  /** AWS ends the session after this many milliseconds. Default: 15 minutes */
  timeout?: number;
}

export interface CodeInterpreterInput {
  code: string;
}

export interface CodeInterpreterResult {
  output: string;
  success: boolean;
  error?: string;
}

// Browser types
export interface BrowserConfig {
  /** Not used: the browser runs on AWS and has no window. */
  headless?: boolean;
  /** The browser is closed when no tool used it for this many milliseconds. Default: 2 minutes */
  timeout?: number;
}

export interface BrowserNavigateInput {
  url: string;
}

export interface BrowserClickInput {
  selector: string;
}

export interface BrowserFillInput {
  selector: string;
  value: string;
}

export interface BrowserResult {
  success: boolean;
  data?: unknown;
  error?: string;
}

/** The parts of the package's clients that are used here. They sign in as the AWS SDK does. */
interface CodeInterpreterClient {
  startSession(options: { timeout?: number }): Promise<unknown>;
  executeCode(params: { code: string; language: string }): Promise<string>;
  stopSession(): Promise<void>;
}
interface BrowserClient {
  navigate(params: BrowserNavigateInput): Promise<void>;
  click(params: BrowserClickInput): Promise<void>;
  fill(params: BrowserFillInput): Promise<void>;
  stopSession(): Promise<void>;
}

/** The same error for each part of the package, when it is not installed. */
function explain(error: unknown): unknown {
  const reason = error instanceof MissingPackageError ? error.cause : error;
  if (!isMissingPackage(reason, BEDROCK_AGENTCORE_METADATA.packageName)) return error;
  const { id, packageName, install, requiredEnv, docsSlug } = BEDROCK_AGENTCORE_METADATA;
  return new MissingDependencyError(id, packageName, install, requiredEnv, docsSlug);
}

async function newCodeInterpreter(): Promise<CodeInterpreterClient> {
  try {
    // @ts-ignore - Optional dependency
    const { CodeInterpreter } = await optionalImport<any>('bedrock-agentcore', () => import('bedrock-agentcore/code-interpreter'), { neededBy: 'The Bedrock code interpreter' });
    return new CodeInterpreter({}) as CodeInterpreterClient;
  } catch (error) {
    throw explain(error);
  }
}

async function newBrowser(): Promise<BrowserClient> {
  try {
    // @ts-ignore - Optional dependency
    const { PlaywrightBrowser } = await optionalImport<any>('bedrock-agentcore', () => import('bedrock-agentcore/browser/playwright'), { neededBy: 'The Bedrock browser' });
    return new PlaywrightBrowser({}) as BrowserClient;
  } catch (error) {
    throw explain(error);
  }
}

/** One browser for each conversation, so that a click finds the page that was opened before. */
const browsers = new Map<string, { client: BrowserClient; opener: object; timer?: ReturnType<typeof setTimeout> }>();

async function closeBrowser(key: string): Promise<void> {
  const open = browsers.get(key);
  browsers.delete(key);
  clearTimeout(open?.timer);
  await open?.client.stopSession().catch(() => {}); // AWS also ends it by itself.
}

async function useBrowser(
  context: ToolExecutionContext | undefined,
  config: BrowserConfig | undefined,
  act: (browser: BrowserClient) => Promise<void>,
  /** The tool that may open a browser, and closes it with its `close()`. */
  opener?: object,
): Promise<BrowserResult> {
  // An Agent gives its name and session.
  const { agentName, sessionId } = (context ?? {}) as { agentName?: string; sessionId?: string };
  const key = JSON.stringify([agentName ?? context?.agentId, sessionId ?? context?.runId]);
  const isNew = !browsers.has(key);
  if (isNew) {
    if (!opener) return { success: false, error: 'No page is open. Open one with bedrockBrowserNavigate first.' };
    const client = await newBrowser();
    if (!browsers.has(key)) browsers.set(key, { client, opener });
  }
  const open = browsers.get(key)!;
  clearTimeout(open.timer);
  try {
    await act(open.client);
    return { success: true };
  } catch (error) {
    if (isNew) await closeBrowser(key);
    if (isMissingPackage(error, 'playwright')) throw new MissingPackageError('playwright', { neededBy: 'The Bedrock browser' }, error);
    return { success: false, error: error instanceof Error ? error.message : String(error) };
  } finally {
    clearTimeout(open.timer);
    if (browsers.get(key) === open) open.timer = setTimeout(() => void closeBrowser(key), config?.timeout ?? 120_000);
  }
}

/**
 * Create a Bedrock Code Interpreter tool
 */
export function bedrockCodeInterpreter(config?: CodeInterpreterConfig): PraisonTool<CodeInterpreterInput, CodeInterpreterResult> {
  return {
    name: 'bedrockCodeInterpreter',
    description: `Execute ${{ python: 'Python', javascript: 'JavaScript', typescript: 'TypeScript' }[config?.language ?? 'python']} code in a secure AWS-managed sandbox. Each call starts afresh. Print a value to see it.`,
    parameters: {
      type: 'object',
      properties: {
        code: {
          type: 'string',
          description: 'The code to execute',
        },
      },
      required: ['code'],
    },
    execute: async ({ code }: CodeInterpreterInput, context?: ToolExecutionContext): Promise<CodeInterpreterResult> => {
      const interpreter = await newCodeInterpreter();
      context?.signal?.throwIfAborted();
      const stop = () => interpreter.stopSession().catch(() => {}); // AWS also ends it by itself.
      const onAbort = () => void stop();
      const timeout = config?.timeout && Math.max(1, Math.ceil(config.timeout / 1000));
      await interpreter.startSession({ ...(timeout && { timeout }) });
      context?.signal?.addEventListener('abort', onAbort, { once: true });
      try {
        const output = await interpreter.executeCode({ code, language: config?.language ?? 'python' });
        // The package returns a failed call as this text.
        const error = /^Error: ([^]*)/.exec(output)?.[1];
        return error === undefined ? { output, success: true } : { output: '', success: false, error };
      } finally {
        context?.signal?.removeEventListener('abort', onAbort);
        await stop();
      }
    },
  };
}

/**
 * Create a Bedrock Browser Navigate tool. Its `close()` closes the browsers it
 * opened: until then, or until `timeout`, they keep the program running.
 */
export function bedrockBrowserNavigate(config?: BrowserConfig): PraisonTool<BrowserNavigateInput, BrowserResult> {
  const tool: PraisonTool<BrowserNavigateInput, BrowserResult> = {
    name: 'bedrockBrowserNavigate',
    parallel: false,
    description: 'Navigate to a URL using cloud-based browser automation.',
    parameters: {
      type: 'object',
      properties: {
        url: {
          type: 'string',
          description: 'The URL to navigate to',
        },
      },
      required: ['url'],
    },
    execute: (input, context) => useBrowser(context, config, (browser) => browser.navigate({ url: input.url }), tool),
    close: async () => {
      const own = [...browsers].filter(([, { opener }]) => opener === tool);
      await Promise.all(own.map(([key]) => closeBrowser(key)));
    },
  };
  return tool;
}

/**
 * Create a Bedrock Browser Click tool
 */
export function bedrockBrowserClick(config?: BrowserConfig): PraisonTool<BrowserClickInput, BrowserResult> {
  return {
    name: 'bedrockBrowserClick',
    parallel: false,
    description: 'Click an element on the page using a CSS selector.',
    parameters: {
      type: 'object',
      properties: {
        selector: {
          type: 'string',
          description: 'CSS selector for the element to click',
        },
      },
      required: ['selector'],
    },
    execute: (input, context) => useBrowser(context, config, (browser) => browser.click({ selector: input.selector })),
  };
}

/**
 * Create a Bedrock Browser Fill tool
 */
export function bedrockBrowserFill(config?: BrowserConfig): PraisonTool<BrowserFillInput, BrowserResult> {
  return {
    name: 'bedrockBrowserFill',
    parallel: false,
    description: 'Fill a form field with text using a CSS selector.',
    parameters: {
      type: 'object',
      properties: {
        selector: {
          type: 'string',
          description: 'CSS selector for the input element',
        },
        value: {
          type: 'string',
          description: 'The value to fill in',
        },
      },
      required: ['selector', 'value'],
    },
    execute: (input, context) => useBrowser(context, config, (browser) => browser.fill({ selector: input.selector, value: input.value })),
  };
}

/**
 * Factory functions for registry
 */
export function createBedrockCodeInterpreterTool(config?: CodeInterpreterConfig): PraisonTool<unknown, unknown> {
  return bedrockCodeInterpreter(config) as PraisonTool<unknown, unknown>;
}

export function createBedrockBrowserNavigateTool(config?: BrowserConfig): PraisonTool<unknown, unknown> {
  return bedrockBrowserNavigate(config) as PraisonTool<unknown, unknown>;
}

export function createBedrockBrowserClickTool(config?: BrowserConfig): PraisonTool<unknown, unknown> {
  return bedrockBrowserClick(config) as PraisonTool<unknown, unknown>;
}

export function createBedrockBrowserFillTool(config?: BrowserConfig): PraisonTool<unknown, unknown> {
  return bedrockBrowserFill(config) as PraisonTool<unknown, unknown>;
}

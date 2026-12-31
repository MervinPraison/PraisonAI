/**
 * DevTools - AI SDK DevTools Integration
 * 
 * Provides optional DevTools integration for debugging AI SDK calls.
 * This is an optional dependency that provides visibility into LLM calls.
 * 
 * - ai 7 with @ai-sdk/devtools 1.x: every AI SDK call in the process is recorded.
 * - ai 6 with @ai-sdk/devtools 0.x: calls made with generateText and streamText
 *   from `praisonai/ai` are recorded.
 * 
 * Recordings are shown by the viewer, a separate command: `npx @ai-sdk/devtools`.
 */

import { notYetHonoured } from '../utils/parity-notice';
import { requireAISDK } from './load-ai-sdk';

// ============================================================================
// Types
// ============================================================================

export interface DevToolsConfig {
  /** Enable DevTools (default: auto-detect from NODE_ENV) */
  enabled?: boolean;
  /** Port of the DevTools viewer (default: AI_SDK_DEVTOOLS_PORT, else 4983) */
  port?: number;
  /** DevTools server host (default: localhost) */
  host?: string;
  /** Project name for DevTools UI */
  projectName?: string;
  /** Custom metadata to include */
  metadata?: Record<string, unknown>;
}

export interface DevToolsState {
  enabled: boolean;
  initialized: boolean;
  port?: number;
  host?: string;
}

// ============================================================================
// Global State
// ============================================================================

/** Port of the viewer that `npx @ai-sdk/devtools` starts. */
const DEFAULT_DEVTOOLS_PORT = 4983;

let devToolsState: DevToolsState = {
  enabled: false,
  initialized: false,
};

let devToolsInstance: unknown = null;

/** Set for @ai-sdk/devtools 0.x (ai 6), which records through model middleware. */
let devToolsMiddleware: (() => unknown) | null = null;

/** ai has no way to remove a telemetry integration, so ours is added once and gated. */
let telemetryRegistered = false;

// ============================================================================
// DevTools Functions
// ============================================================================

/**
 * Enable AI SDK DevTools for debugging.
 * 
 * @example
 * ```typescript
 * // Enable in development
 * if (process.env.NODE_ENV === 'development') {
 *   await enableDevTools();
 * }
 * ```
 * 
 * @example With configuration
 * ```typescript
 * await enableDevTools({
 *   port: 4983
 * });
 * ```
 */
export async function enableDevTools(config?: DevToolsConfig): Promise<void> {
  if (devToolsState.initialized && devToolsState.enabled) {
    return; // Already enabled
  }

  // Check if we should enable
  const shouldEnable = config?.enabled ?? 
    (process.env.NODE_ENV === 'development' || process.env.PRAISONAI_DEVTOOLS === 'true');

  if (!shouldEnable) {
    if (config?.enabled === undefined && process.env.NODE_ENV !== 'production') {
      console.warn(
        '⚠️  DevTools is not recording: set NODE_ENV=development or PRAISONAI_DEVTOOLS=true, ' +
        'or call enableDevTools({ enabled: true }).'
      );
    }
    return;
  }

  // The DevTools package reads its port from the environment when it is loaded.
  if (config?.port !== undefined) process.env.AI_SDK_DEVTOOLS_PORT = String(config.port);
  const port = Number(process.env.AI_SDK_DEVTOOLS_PORT) || DEFAULT_DEVTOOLS_PORT;

  try {
    // Try to import @ai-sdk/devtools (optional dependency)
    // @ts-ignore - Optional dependency
    const devtools: any = await import('@ai-sdk/devtools');

    if (typeof devtools.enableDevTools === 'function') {
      await devtools.enableDevTools({
        port: config?.port,
        host: config?.host,
        projectName: config?.projectName,
        metadata: config?.metadata,
      });
    } else {
      for (const option of ['host', 'projectName', 'metadata'] as const) {
        if (config?.[option] !== undefined) {
          notYetHonoured('enableDevTools', option, '@ai-sdk/devtools has no such setting.');
        }
      }
      const sdk = await requireAISDK('enableDevTools');
      if (typeof devtools.DevToolsTelemetry === 'function' && typeof sdk.registerTelemetry === 'function') {
        if (!telemetryRegistered) {
          sdk.registerTelemetry(new Proxy(devtools.DevToolsTelemetry(), {
            get: (target, key) => (devToolsState.enabled ? Reflect.get(target, key) : undefined),
          }));
          telemetryRegistered = true;
        }
      } else if (typeof devtools.devToolsMiddleware === 'function' && typeof sdk.wrapLanguageModel === 'function') {
        devtools.devToolsMiddleware(); // throws here, not in a later model call, when it cannot be used
        devToolsMiddleware = devtools.devToolsMiddleware;
      } else {
        throw new Error('the installed versions of @ai-sdk/devtools and ai do not work together');
      }
    }

    devToolsInstance = devtools;
    devToolsState = { enabled: true, initialized: true, port, host: config?.host || 'localhost' };
    console.log(
      `🔧 AI SDK DevTools is recording. Run "npx @ai-sdk/devtools" and open http://${devToolsState.host}:${port}`
    );
  } catch (error: any) {
    const missing = error.code === 'ERR_MODULE_NOT_FOUND' || error.code === 'MODULE_NOT_FOUND';
    if (missing && String(error.message).split('\n')[0].includes('@ai-sdk/devtools')) {
      console.warn(
        '⚠️  @ai-sdk/devtools not installed. Install with:\n' +
        '   npm install @ai-sdk/devtools\n' +
        '   or: pnpm add @ai-sdk/devtools'
      );
    } else {
      console.warn('⚠️  DevTools is not recording:', error.message);
    }
    
    devToolsState = {
      enabled: false,
      initialized: true,
    };
  }
}

/**
 * Disable DevTools.
 */
export async function disableDevTools(): Promise<void> {
  if (!devToolsState.enabled) {
    return;
  }

  try {
    if (devToolsInstance && typeof (devToolsInstance as any).disableDevTools === 'function') {
      await (devToolsInstance as any).disableDevTools();
    }
  } catch {
    // Ignore errors during disable
  }

  devToolsState = {
    enabled: false,
    initialized: true,
  };
  devToolsInstance = null;
  devToolsMiddleware = null;
}

/** The model, recorded by DevTools when that needs model middleware (ai 6). */
export function withDevTools(model: any, sdk: any): any {
  if (!devToolsMiddleware || typeof model === 'string') return model;
  return sdk.wrapLanguageModel({ model, middleware: devToolsMiddleware() });
}

/**
 * Check if DevTools is enabled.
 */
export function isDevToolsEnabled(): boolean {
  return devToolsState.enabled;
}

/**
 * Get DevTools state.
 */
export function getDevToolsState(): DevToolsState {
  return { ...devToolsState };
}

/**
 * Get DevTools URL.
 */
export function getDevToolsUrl(): string | null {
  if (!devToolsState.enabled) {
    return null;
  }
  return `http://${devToolsState.host || 'localhost'}:${devToolsState.port || DEFAULT_DEVTOOLS_PORT}`;
}

// ============================================================================
// Middleware for DevTools
// ============================================================================

/**
 * Create middleware that logs to DevTools, for `wrapLanguageModel()` of the AI SDK.
 * 
 * @example
 * ```typescript
 * import { wrapLanguageModel } from 'ai';
 * const model = wrapLanguageModel({ model: openai('gpt-6-luna'), middleware: createDevToolsMiddleware() });
 * ```
 */
export function createDevToolsMiddleware(): any {
  return {
    transformParams: async ({ params }: { params: any }) => {
      if (!devToolsState.enabled) {
        return params;
      }

      // Add DevTools metadata
      return {
        ...params,
        experimental_telemetry: {
          ...params.experimental_telemetry,
          isEnabled: true,
          metadata: {
            ...params.experimental_telemetry?.metadata,
            devtools: true,
          },
        },
      };
    },
  };
}

// ============================================================================
// Auto-enable in Development
// ============================================================================

/**
 * Auto-enable DevTools if in development mode.
 * Call this at app startup.
 */
export async function autoEnableDevTools(): Promise<void> {
  const isDev = process.env.NODE_ENV === 'development';
  const isExplicitlyEnabled = process.env.PRAISONAI_DEVTOOLS === 'true';
  const isExplicitlyDisabled = process.env.PRAISONAI_DEVTOOLS === 'false';

  if (isExplicitlyDisabled) {
    return;
  }

  if (isDev || isExplicitlyEnabled) {
    await enableDevTools();
  }
}

/**
 * AgentOS Configuration
 * 
 * This module defines the configuration interface for AgentOS.
 * It follows PraisonAI's principle of sensible defaults with explicit overrides.
 * 
 * @example
 * ```typescript
 * const config: AgentOSConfig = {
 *   name: 'My AI App',
 *   port: 9000,
 *   debug: true
 * };
 * ```
 */
import { requireBindToken } from '../utils/bind-guard';
import { setHidden } from '../utils/hidden';

/**
 * Configuration for AgentOS.
 * 
 * All properties are optional with sensible defaults.
 */
export interface AgentOSConfig {
    /** Name of the application (default: "PraisonAI App") */
    name?: string;

    /** Host address to bind to (default: "127.0.0.1") */
    host?: string;

    /** Port number to listen on (default: 8000) */
    port?: number;

    /** Not supported, and says so when set: run your script with `node --watch` instead. */
    reload?: boolean;

    /**
     * Sites whose pages may call the API (default: ["*"]). Without an `apiKey`
     * the default covers only pages served on this machine; set `["*"]`
     * yourself to open it to every site.
     */
    corsOrigins?: string[];

    /** API route prefix (default: "/api") */
    apiPrefix?: string;

    /** Page that shows the endpoints (default: "/docs"). Loads Swagger UI from jsDelivr. */
    docsUrl?: string;

    /** URL for OpenAPI schema (default: "/openapi.json") */
    openapiUrl?: string;

    /** `true` is short for `logLevel: 'debug'`; a `logLevel` of your own comes first (default: false) */
    debug?: boolean;

    /**
     * The least important messages to print (default: "info"): "debug" adds what
     * the agents do, "warn" and "error" also leave out the lines about the start.
     * When you set it, it applies to all agents of the process, in place of `LOGLEVEL`.
     */
    logLevel?: 'debug' | 'info' | 'warn' | 'error';

    /** Not supported, and says so when above 1: run several processes behind a load balancer instead. */
    workers?: number;

    /** Ends a chat turn that takes longer than this many seconds, when you set it. Without it a turn may take as long as it needs. */
    timeout?: number;

    /** Additional metadata for the app */
    metadata?: Record<string, any>;

    /**
     * Conversations (one per agent and `session_id`) kept in memory (default: 1000).
     * Above that the least recently used one is dropped; an agent with a `db`
     * loads it back from there, any other starts that conversation afresh.
     */
    maxSessions?: number;

    /** Optional API key for route protection (or set PRAISONAI_AGENTOS_API_KEY) */
    apiKey?: string;
}

/**
 * Default configuration values for AgentOS.
 */
export const DEFAULT_AGENTOS_CONFIG: Required<Omit<AgentOSConfig, 'metadata'>> & { metadata: Record<string, any> } = {
    name: 'PraisonAI App',
    host: '127.0.0.1',
    port: 8000,
    reload: false,
    corsOrigins: ['*'],
    apiPrefix: '/api',
    docsUrl: '/docs',
    openapiUrl: '/openapi.json',
    debug: false,
    logLevel: 'info',
    workers: 1,
    timeout: 60,
    maxSessions: 1000,
    apiKey: '',
    metadata: {},
};

/** Bind-guard labels shared by mergeConfig() and AgentOS.serve(). */
export const AGENTOS_BIND = { server: 'AgentOS', hint: 'Set apiKey (or PRAISONAI_AGENTOS_API_KEY)' };

/**
 * Merge user config with defaults.
 */
export function mergeConfig(userConfig?: AgentOSConfig): Required<Omit<AgentOSConfig, 'metadata'>> & { metadata: Record<string, any> } {
    const apiKey = userConfig?.apiKey ?? process.env.PRAISONAI_AGENTOS_API_KEY ?? '';

    const merged = {
        ...DEFAULT_AGENTOS_CONFIG,
        ...userConfig,
        logLevel: userConfig?.logLevel ?? (userConfig?.debug ? 'debug' : DEFAULT_AGENTOS_CONFIG.logLevel),
        maxSessions: userConfig?.maxSessions ?? DEFAULT_AGENTOS_CONFIG.maxSessions,
        apiKey,
        metadata: {
            ...DEFAULT_AGENTOS_CONFIG.metadata,
            ...userConfig?.metadata,
        },
    };
    if (apiKey) setHidden(merged, { apiKey });

    requireBindToken(merged.host, merged.apiKey, AGENTOS_BIND);

    return merged;
}

/**
 * AgentAppConfig - Silent alias for AgentOSConfig (backward compatibility)
 * @deprecated Use AgentOSConfig instead
 */
export type AgentAppConfig = AgentOSConfig;
